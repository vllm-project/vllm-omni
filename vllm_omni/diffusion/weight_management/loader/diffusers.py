# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Construct Diffusers orchestration around declared, checkpoint-free HF components."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping

from diffusers import ConfigMixin, DiffusionPipeline, pipelines
from diffusers.pipelines.pipeline_loading_utils import _get_pipeline_class
from torch import nn

from vllm_omni.diffusion.model_loader.construct import _weight_class, hf_component
from vllm_omni.diffusion.models.diffusers_adapter.pipeline_diffusers_adapter import (
    _DIFFUSERS_CONFIG_LOAD_KWARGS,
    DiffusersAdapterPipeline,
)
from vllm_omni.diffusion.models.diffusers_adapter.pipeline_utils import (
    get_pipeline_utils_for_config,
    resolve_diffusers_pipeline_class,
)

from ..components import ComponentDecl, Role, declare_components
from ..errors import ConstructionError
from ..interfaces import StartupContext


def _component_class(library: str, name: str) -> type:
    """Resolve an installed HF or pipeline-local component class from index metadata."""
    module = getattr(pipelines, library, None)
    if module is None:
        module = importlib.import_module(library)
    cls = getattr(module, name)
    if not isinstance(cls, type):
        raise ConstructionError("Diffusers component must resolve to a class", where=f"{library}.{name}")
    return cls


def _role(name: str) -> Role:
    """Assign the RFC component role from its model_index key."""
    if name in ("transformer", "transformer_2", "unet", "prior", "decoder"):
        return "dit"
    if name.startswith("text_encoder"):
        return "text_encoder"
    if name == "image_encoder":
        return "image_encoder"
    if name in ("vae", "vqvae", "movq"):
        return "vae"
    return "other"


def build_diffusers_pipeline(ctx: StartupContext) -> DiffusersAdapterPipeline:
    """Load JSON/nonweights and construct declared model roots without pretrained reads.

    Model components use the existing HF rule dispatch. Pipeline constructor
    options are filtered by its signature; placement and tensor writes remain
    owned by the unified Loader lifecycle.
    """
    config = ctx.od_config
    load_kwargs = {"torch_dtype": config.dtype, "revision": config.revision, **config.diffusers_load_kwargs}
    forbidden = {"quantization_config", "dduf_file", "device_map"}.intersection(load_kwargs)
    if config.quantization_config is not None:
        forbidden.add("OmniDiffusionConfig.quantization_config")
    if forbidden:
        raise ConstructionError("unsupported unified Diffusers loading arguments: " + ", ".join(sorted(forbidden)))
    if not isinstance(config.model, str) or not config.model:
        raise ConstructionError("Diffusers construction requires a model path")
    adapter = DiffusersAdapterPipeline(od_config=config, device=ctx.device)
    get_pipeline_utils_for_config(config).update_load_kwargs(config, load_kwargs)
    forbidden = {"quantization_config", "dduf_file", "device_map"}.intersection(load_kwargs)
    if forbidden:
        raise ConstructionError("unsupported unified Diffusers loading arguments: " + ", ".join(sorted(forbidden)))
    config_options = {key: load_kwargs[key] for key in _DIFFUSERS_CONFIG_LOAD_KWARGS if key in load_kwargs}
    index = DiffusionPipeline.load_config(config.model, **config_options)
    if not isinstance(index, Mapping):
        raise ConstructionError("Diffusers model_index must be a mapping")
    selected = resolve_diffusers_pipeline_class(config)
    loader_class = (
        selected if selected is not None and selected is not config.diffusers_pipeline_cls else DiffusionPipeline
    )
    cls = _get_pipeline_class(loader_class, config=index)
    if not isinstance(cls, type) or not issubclass(cls, DiffusionPipeline):
        raise ConstructionError("Diffusers pipeline must resolve to a DiffusionPipeline class")
    accepted = set(inspect.signature(cls).parameters)
    component_names, _ = getattr(cls, "_get_signature_keys")(cls)
    entries: dict[str, tuple[str, str] | None] = {}
    init_kwargs: dict[str, object] = {}
    for name, value in index.items():
        if not isinstance(name, str) or name.startswith("_") or name not in accepted:
            continue
        if name not in component_names or not isinstance(value, (list, tuple)):
            init_kwargs[name] = value
            continue
        if len(value) != 2 or not all(item is None or isinstance(item, str) and item for item in value):
            raise ConstructionError("invalid Diffusers component declaration", where=name)
        library, class_name = value
        if library is None and class_name is None:
            entries[name] = None
        elif isinstance(library, str) and isinstance(class_name, str):
            entries[name] = library, class_name
        else:
            raise ConstructionError("Diffusers component needs both library and class", where=name)
        if name in load_kwargs:
            if load_kwargs[name] is not None:
                raise ConstructionError("unified Diffusers components must be constructed from model_index", where=name)
            entries[name] = None
    subfolder = load_kwargs.get("subfolder")
    if subfolder is not None and not isinstance(subfolder, str):
        raise ConstructionError("Diffusers subfolder must be a string")
    common = {
        key: load_kwargs[key]
        for key in ("revision", "local_files_only", "cache_dir", "force_download", "token", "trust_remote_code")
        if key in load_kwargs
    }
    declarations = []
    for name, entry in entries.items():
        if entry is None:
            init_kwargs[name] = None
            continue
        component_class = _component_class(*entry)
        folder = f"{subfolder.rstrip('/')}/{name}" if subfolder else name
        options = dict(common, subfolder=folder)
        factory = getattr(component_class, "from_pretrained", None)
        if callable(factory):
            if _weight_class(component_class):
                options["torch_dtype"] = load_kwargs["torch_dtype"]
                if "variant" in load_kwargs:
                    options["variant"] = load_kwargs["variant"]
            component = hf_component(factory, config.model, **options)
        elif issubclass(component_class, ConfigMixin):
            component_config = getattr(component_class, "load_config")(config.model, **options)
            component = getattr(component_class, "from_config")(component_config)
        else:
            raise ConstructionError("Diffusers component has no configuration loader", where=name)
        init_kwargs[name] = component
        if isinstance(component, nn.Module):
            declarations.append(ComponentDecl(name, _role(name), f"_pipeline.{name}"))
    init_kwargs.update((key, value) for key, value in load_kwargs.items() if key in accepted and key not in entries)
    adapter.attach_structure_only_pipeline(cls(**init_kwargs))
    declare_components(adapter, declarations)
    return adapter
