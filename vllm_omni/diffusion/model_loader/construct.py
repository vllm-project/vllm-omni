# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-facing structure factories and source declarations, without payload reads.

Legacy closures and HF factories retain their original calls. Unified factories
record sources in the active StructureContext for later Loader stages.
"""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.checkpoint import CheckpointMetadata, detect_format, inspect_file
from vllm_omni.diffusion.weight_management.loader.context import StructureContext, current_context
from vllm_omni.diffusion.weight_management.loader.rules.types import RuleTable
from vllm_omni.diffusion.weight_management.loader.trap import call_location
from vllm_omni.diffusion.weight_management.startup import process_weight_backend

T = TypeVar("T")
ModelT = TypeVar("ModelT", bound=nn.Module)


@dataclass(frozen=True)
class WeightSource:
    """Immutable ordered checkpoint selection; paths and keys are resolved later."""

    location: str
    files: tuple[str, ...] = ()
    subfolder: str | None = None
    revision: str | None = None
    format: Literal["safetensors", "torch"] = "safetensors"
    weights_only: bool = True
    nested_key: str | None = None
    strip_prefix: str = ""
    add_prefix: str = ""
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject malformed boundary fields without resolving or opening sources."""
        _validate_source(self)


@dataclass(frozen=True)
class BufferSource:
    """Checkpoint-backed nonpersistent buffer, with shape/dtype declared by a model."""

    buffer: str
    location: str
    file: str
    key: str | None = None
    format: Literal["safetensors", "torch"] = "safetensors"
    weights_only: bool = True

    def __post_init__(self) -> None:
        """Validate the declaration without reading its checkpoint payload."""
        _validate_source(self)


def _validate_source(source: WeightSource | BufferSource) -> None:
    """Check frozen source field types and supported formats at declaration time."""
    if not isinstance(source.location, str) or not source.location:
        raise ConstructionError("source location must be a nonempty string")
    if source.format not in ("safetensors", "torch") or type(source.weights_only) is not bool:
        raise ConstructionError("source format/weights_only is invalid")
    for name, value in vars(source).items():
        if name in ("files", "include", "exclude"):
            if not isinstance(value, tuple) or any(not isinstance(item, str) for item in value):
                raise ConstructionError(f"source {name} must be a tuple of strings")
        elif name not in ("weights_only",) and value is not None and not isinstance(value, str):
            raise ConstructionError(f"source {name} must be a string or None")
    if isinstance(source, BufferSource) and (not source.buffer or not source.file):
        raise ConstructionError("buffer source requires buffer and file names")


WeightWriter = Callable[[nn.Module, Iterable[tuple[str, torch.Tensor]]], Iterable[str] | None]


@dataclass(frozen=True)
class WeightDeclaration:
    """One module's ordered sources, rules, and optional writer, owned until close."""

    module: nn.Module
    sources: tuple[WeightSource | BufferSource, ...]
    rules: RuleTable | str | None
    writer: WeightWriter | None
    stage_dtype: torch.dtype


def is_building_structure() -> bool:
    """Return true only while the process singleton is in CONSTRUCT."""
    context = current_context()
    return context is not None and context.phase == "CONSTRUCT"


def _require_construct() -> StructureContext:
    """Require unified CONSTRUCT state or raise LifecycleError with caller location."""
    context = current_context()
    if process_weight_backend() is not WeightBackend.UNIFIED or context is None or context.phase != "CONSTRUCT":
        raise LifecycleError(
            "component creation/declaration requires unified construction",
            where=call_location(),
            fix="create components in the pipeline constructor",
        )
    return context


def inspect_checkpoint(
    path: str,
    *,
    format: Literal["safetensors", "torch"] | None = None,
    weights_only: bool = True,
    nested_key: str | None = None,
) -> CheckpointMetadata:
    """Return immutable layout metadata, detecting the container when format is omitted."""
    context = current_context()
    if context is None or context.phase != "CONSTRUCT":
        raise LifecycleError("checkpoint inspection requires structure construction", where=call_location())
    if format not in (None, "safetensors", "torch") or type(weights_only) is not bool:
        raise ConstructionError("invalid checkpoint format/weights_only", where=path)
    if format is None:
        format = detect_format(Path(path))
    metadata = inspect_file(
        Path(path), format=format, weights_only=weights_only, nested_key=nested_key, trap=context.trap
    )
    context.checkpoint_metadata.append(metadata)
    return metadata


def build_component(*, legacy: Callable[[], T], unified: Callable[[], T]) -> T:
    """Execute exactly one factory; unified factories require constructor lifetime."""
    if process_weight_backend() is WeightBackend.LEGACY:
        return legacy()
    _require_construct()
    return unified()


def declare_weights(
    module: nn.Module,
    *,
    sources: WeightSource | BufferSource | Sequence[WeightSource | BufferSource],
    rules: RuleTable | str | None = None,
    writer: WeightWriter | None = None,
) -> None:
    """Register a module once during CONSTRUCT; nested modules own their subtrees.

    Sources retain input order. Writers are not executed here. Duplicate or
    malformed registrations raise ConstructionError; wrong phases raise LifecycleError.
    """
    context = _require_construct()
    if not isinstance(module, nn.Module):
        raise ConstructionError("declare_weights requires an nn.Module", where=call_location())
    if id(module) in context.declarations:
        raise ConstructionError("duplicate weight declaration", where=call_location())
    values = (sources,) if isinstance(sources, (WeightSource, BufferSource)) else tuple(sources)
    if not values or any(not isinstance(value, (WeightSource, BufferSource)) for value in values):
        raise ConstructionError("sources must contain WeightSource or BufferSource declarations")
    if writer is not None and not callable(writer):
        raise ConstructionError("writer must be callable")
    if rules is not None:
        from vllm_omni.diffusion.weight_management.loader.rules import resolve_table

        rules = resolve_table(rules)

    context.declarations[id(module)] = WeightDeclaration(
        module,
        values,
        rules,
        writer,
        next(
            (parameter.dtype for parameter in module.parameters() if parameter.is_floating_point()),
            torch.get_default_dtype(),
        ),
    )


def _rule_for(cls: type) -> RuleTable:
    """Resolve a checked-in class table; missing tables fail before construction."""
    name = f"{cls.__module__}.{cls.__qualname__}"
    public_module = cls.__module__.partition(".")[0]
    if public_module in ("transformers", "diffusers"):
        module = importlib.import_module(public_module)
        if getattr(module, cls.__name__, None) is cls:
            name = f"{public_module}.{cls.__name__}"
    from vllm_omni.diffusion.weight_management.loader.rules import TABLES, resolve_table

    table = TABLES.get(name)
    if table is None:
        raise ConstructionError(
            f"missing checked-in rule table for {name}",
            where=call_location(),
            fix=f"python -m vllm_omni.diffusion.weight_management.loader.rules.generate {name}",
        )
    return resolve_table(table)


def _weight_class(cls: type) -> bool:
    """Classify AutoModel and concrete HF model types without classifying tokenizers."""
    from diffusers import ModelMixin
    from transformers import PreTrainedModel
    from transformers.models.auto.auto_factory import _BaseAutoModelClass

    return issubclass(cls, (PreTrainedModel, ModelMixin, _BaseAutoModelClass))


def _has_quantizer(value: object) -> bool:
    """Detect embedded loading quantizers, including nested model configurations."""
    if isinstance(value, Mapping):
        return any(
            (key == "quantization_config" and item is not None) or _has_quantizer(item) for key, item in value.items()
        )
    if isinstance(value, (tuple, list)):
        return any(_has_quantizer(item) for item in value)
    return False


def _hf_dispatch(cls: type[ModelT], model: str, subfolder: str | None, kwargs: dict[str, Any]) -> ModelT:
    """Build a weight-bearing HF class from JSON and declare its checked-in rules.

    kwargs retain the upstream HF compatibility interface. Loading-mechanism
    arguments are rejected; config/source keys are separated from constructor args.
    No pretrained factory or payload reader executes on this path.
    """
    from diffusers import ModelMixin
    from transformers import AutoConfig
    from transformers.models.auto.auto_factory import _BaseAutoModelClass, _get_model_class

    _require_construct()
    forbidden = {
        "device_map",
        "quantization_config",
        "offload_folder",
        "weights_name",
        "use_safetensors",
        "from_tf",
        "from_flax",
        "state_dict",
        "gguf_file",
        "filename",
        "weight_name",
        "key_mapping",
        "max_memory",
        "offload_buffers",
        "offload_state_dict",
        "device_mesh",
        "tp_plan",
        "tp_size",
        "distributed_config",
        "output_loading_info",
        "ignore_mismatched_sizes",
        "disable_mmap",
        "parallel_config",
        "use_flashpack",
        "flashpack_kwargs",
        "adapter_kwargs",
        "adapter_name",
        "use_kernels",
        "allow_all_kernels",
        "kernel_config",
    }.intersection(kwargs)
    if kwargs.get("low_cpu_mem_usage") is False:
        forbidden.add("low_cpu_mem_usage=False")
    if forbidden:
        raise ConstructionError(
            f"unsupported HF loading arguments: {', '.join(sorted(forbidden))}", where=call_location()
        )
    options = dict(kwargs)
    options.pop("low_cpu_mem_usage", None)
    config_keys = ("revision", "local_files_only", "token", "cache_dir", "force_download", "trust_remote_code")
    config_options = {key: options.pop(key) for key in config_keys if key in options}
    if subfolder is not None:
        config_options["subfolder"] = subfolder
    variant = options.pop("variant", None)
    if variant is not None and (not isinstance(variant, str) or not variant):
        raise ConstructionError("HF variant must be a nonempty string")
    config = options.pop("config", None)
    is_auto = issubclass(cls, _BaseAutoModelClass)
    if config is None:
        if issubclass(cls, ModelMixin):
            config = getattr(cls, "load_config")(model, **config_options)
        else:
            config_class = AutoConfig if is_auto else getattr(cls, "config_class")
            config = config_class.from_pretrained(model, **config_options)
    if _has_quantizer(config if isinstance(config, Mapping) else config.to_dict()):
        raise ConstructionError("embedded quantization_config cannot be applied by structure construction")
    if is_auto:
        if type(config) in getattr(cls, "_model_mapping"):
            cls = _get_model_class(config, getattr(cls, "_model_mapping"))
        elif config_options.get("trust_remote_code") is True and cls.__name__ in getattr(config, "auto_map", {}):
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            cls = get_class_from_dynamic_module(config.auto_map[cls.__name__], model, **config_options)
        else:
            raise ConstructionError(f"cannot resolve AutoModel class {cls.__name__} from its configuration")
    table = _rule_for(cls)
    from vllm_omni.diffusion.weight_management.loader.rules.execution import constructor_dtype

    dtype = constructor_dtype(table, config, options.pop("torch_dtype", options.pop("dtype", None)))
    options["torch_dtype" if issubclass(cls, ModelMixin) else "dtype"] = dtype
    allowed = set(inspect.signature(cls).parameters) - {"self", "config"}
    allowed |= {"dtype", "torch_dtype", "attn_implementation", "experts_implementation"}
    if set(options) - allowed:
        raise ConstructionError(f"unsupported HF constructor arguments: {', '.join(sorted(set(options) - allowed))}")
    constructor = getattr(cls, "from_config" if issubclass(cls, ModelMixin) else "_from_config")
    if issubclass(cls, ModelMixin) and dtype is not None:
        with set_default_torch_dtype(dtype):
            result = constructor(config, **options)
    else:
        result = constructor(config, **options)
    if not isinstance(result, cls):
        raise ConstructionError(
            f"HF configuration factory must return an instance of {cls.__module__}.{cls.__qualname__}",
            where=call_location(),
        )
    for callback in table.post_construct:
        method = getattr(result, callback, None)
        if method is not None:
            method()
        else:
            from vllm.utils.import_utils import resolve_obj_by_qualname

            resolve_obj_by_qualname(callback)(result)
    files = (f"*.{variant}*.safetensors",) if variant is not None else ()
    declare_weights(
        result,
        sources=WeightSource(model, files=files, subfolder=subfolder, revision=kwargs.get("revision")),
        rules=table,
    )
    return result


def hf_component(factory: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Call a legacy HF factory unchanged, or dispatch a bound model constructor.

    args/kwargs follow from_pretrained. Unified weight calls accept one model path
    and keyword options. Non-model factories retain their original arguments.
    """
    if process_weight_backend() is WeightBackend.LEGACY:
        return factory(*args, **kwargs)
    cls = getattr(factory, "__self__", None)
    if not isinstance(cls, type):
        raise ConstructionError("HF construction requires a bound classmethod", where=call_location())
    if not _weight_class(cls):
        return factory(*args, **kwargs)
    _require_construct()
    options = dict(kwargs)
    model = args[0] if args else options.pop("pretrained_model_name_or_path", None)
    if len(args) > 1 or not isinstance(model, (str, os.PathLike)):
        raise ConstructionError("HF construction requires one model path and keyword constructor arguments")
    return _hf_dispatch(cls, os.fspath(model), options.pop("subfolder", None), options)
