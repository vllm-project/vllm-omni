# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Utilities for resolving real models to their tiny model equivalents.
"""

import logging
import os
import tempfile
from collections.abc import Callable
from dataclasses import fields
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import vllm.distributed.parallel_state as ps
from diffusers import ModelMixin
from diffusers.pipelines.pipeline_loading_utils import _get_pipeline_class, simple_get_class_obj
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from transformers import PretrainedConfig, PreTrainedModel
from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.models.utils import WeightsMapper

from tests.model_tests.config_types import ACC_DESCRIPTORS, ModelAccs
from vllm_omni.diffusion.data import DiffusionParallelConfig, resolve_model_class_name
from vllm_omni.entrypoints.omni import Omni

TINY_MODEL_DIR = os.path.join(tempfile.gettempdir(), "vllm-omni-tiny-models")
TINY_CONFIGS_DIR = Path(__file__).parent.parent / "tiny_configs"


logger = logging.getLogger(__name__)


def resolve_tiny_model_path(model: str) -> str:
    """Given a real model name/path, resolve it to a tiny model path.

    Raises ValueError if the pipeline class cannot be determined (invalid
    model). Returns the original model path if no tiny builder exists yet."""
    # NOTE: For now, this is to avoid a circular dependency, since this is
    # the only place we actually depend on the test settings.
    from tests.model_tests.model_settings import MODEL_TEST_SETTINGS

    pipeline_class = resolve_model_class_name(model)
    if pipeline_class is None:
        raise ValueError(
            f"Cannot resolve pipeline class for model: {model}. The model path may be invalid or its config unreadable."
        )

    test_opts = MODEL_TEST_SETTINGS.get(pipeline_class)
    if test_opts is None:
        logger.warning(
            "No tiny model builder for pipeline %s (model: %s). Using original model.",
            pipeline_class,
            model,
        )
        return model

    return test_opts.builder()


### helpers for building Diffusion Models
def get_required_device_count(accelerations: list[ModelAccs] | None) -> int:
    """Compute the minimum number of devices needed for a set of accelerations.
    The total is the product of all parallel dimensions (defaulting to 1).

    If not enough devices are available for a test group's accelerations,
    that test will be skipped."""
    count = 1
    if accelerations is None:
        return count

    for acc in accelerations:
        descriptor = ACC_DESCRIPTORS[acc]
        if descriptor.device_count_key is not None:
            count *= descriptor.omni_parallel_kwargs[descriptor.device_count_key]
    return count


def build_parallel_config_from_diff_accelerations(accelerations: list[ModelAccs]) -> DiffusionParallelConfig | None:
    """Given a list of accelerations pertaining to the current test group,
    build the parallel config needed for the Omni() object (if any)."""
    config_kwargs = {}
    for acc in accelerations:
        update_dict = ACC_DESCRIPTORS[acc].omni_parallel_kwargs
        config_kwargs.update(update_dict)
    if config_kwargs:
        return DiffusionParallelConfig(**config_kwargs)
    return None


### Offline Omni() object builder
def build_omni_from_diff_accelerations(accelerations: list[ModelAccs] | None, **kwargs) -> Omni:
    """Given one or more acceleration types, build the corresponding Omni() object."""
    # Coerce to a list and build the parallel config, since that depends on the accelerations
    if accelerations is None:
        accelerations = []
    parallel_config = build_parallel_config_from_diff_accelerations(accelerations)

    # Then add anything else that's a top-level kwarg
    acc_kwargs = {}
    if parallel_config is not None:
        acc_kwargs["parallel_config"] = parallel_config
    for acc in accelerations:
        update_dict = ACC_DESCRIPTORS[acc].omni_kwargs
        acc_kwargs.update(update_dict)

    # Keys passed through should mostly be things like enforce_eager;
    # if there's overlap, it's probably due to a misconfiguration
    shared_keys = acc_kwargs.keys() & kwargs.keys()
    if shared_keys:
        raise ValueError(f"Explicit Omni kwargs and inferred Omni kwargs for accelerations overlap: {shared_keys}")
    omni_kwargs = {**acc_kwargs, **kwargs}
    return Omni(**omni_kwargs)


### Online server flag builder
def build_server_args_from_diff_accelerations(accelerations: list[ModelAccs] | None) -> list[str]:
    """Given one or more acceleration types, build the corresponding CLI args
    for launching an OmniServer subprocess."""
    if accelerations is None:
        return []
    args = []
    for acc in accelerations:
        acc_cli_args = ACC_DESCRIPTORS[acc].cli_args
        args.extend(acc_cli_args)
    return args


### Reusable builder utils for making tiny models from HF libs
def get_tiny_model_path(name: str) -> str:
    """Get the path to this model's tiny dir to export to."""
    path = os.path.join(TINY_MODEL_DIR, name)
    os.makedirs(path, exist_ok=True)
    return path


def _diffusers_from_config(cls, pretrained_model_name_or_path, transform, **kwargs):
    """Replacement for ModelMixin.from_pretrained that initializes random weights."""
    subfolder = kwargs.get("subfolder")
    load_kwargs = {"subfolder": subfolder} if subfolder else {}
    config = cls.load_config(pretrained_model_name_or_path, **load_kwargs)
    if subfolder is not None and subfolder in transform:
        config = transform[subfolder](dict(config))
    return cls.from_config(config)


def _transformers_from_config(cls, pretrained_model_name_or_path, transform, **kwargs):
    """Replacement for PreTrainedModel.from_pretrained that initializes random weights.

    Uses the model's own config_class (every PreTrainedModel subclass
    declares one) so the raw dict can be transformed before constructing
    the config object.
    """
    subfolder = kwargs.get("subfolder")
    load_kwargs = {"subfolder": subfolder} if subfolder else {}
    config_dict, _ = PretrainedConfig.get_config_dict(pretrained_model_name_or_path, **load_kwargs)
    if subfolder is not None and subfolder in transform:
        config_dict = transform[subfolder](config_dict)
    config = cls.config_class.from_dict(config_dict)
    return cls(config)


def build_tiny_from_configs(
    pipeline_name: str,
    model_id: str,
    configs_dir: str | Path | None = None,
    transform: dict[str | None, Callable[[dict], dict]] | None = None,
) -> str:
    """Build a tiny diffusion model with random weights.

    Args:
        pipeline_name: Name of the pipeline (used as output directory name).
        model_id: HuggingFace model ID for loading upstream components
            (tokenizer, scheduler, and any component without a vendored
            config or transform) that don't have vendored configs.
        configs_dir: Path to a directory containing vendored config files
            (model_index.json and per-component config.json).
        transform: Maps a component (subfolder) name or None to a function that
            transforms a config dict. For subfolder keys, the function takes
            that component's raw config dict (fetched from model_id) and returns
            a shrunk one, applied only when that component has no vendored config
            in configs_dir. For None key, the function transforms the pipeline's
            model_index.json config dict. Lets each pipeline encode exactly the
            transforms it needs (layer counts, config-level fields, and any
            component-internal width that isn't read by another component),
            including keeping sibling config fields in sync (e.g. layer_types
            matching num_hidden_layers).

    Returns:
        Path to the saved tiny model directory with safetensors weights.
    """
    model_dir = get_tiny_model_path(pipeline_name)
    config_dir = Path(configs_dir) if configs_dir is not None else None
    transform = transform or {}

    if config_dir is None and not transform:
        raise ValueError(
            f"Neither configs_dir nor transform given for {pipeline_name!r}. Pass a "
            "configs_dir with vendored configs, and/or transform={{name: fn}} to shrink "
            f"specific components fetched from the upstream model {model_id!r}."
        )

    # model_index.json comes from the vendored configs_dir when it's there, otherwise
    # from model_id. Independent of the per-component checks below, so a configs_dir
    # can vendor just one component without also needing its own model_index.json.
    vendored_index = config_dir is not None and (config_dir / "model_index.json").exists()
    config_dict = DiffusionPipeline.load_config(config_dir if vendored_index else model_id)
    if None in transform:
        config_dict = transform[None](dict(config_dict))
    pipeline_cls = _get_pipeline_class(DiffusionPipeline, config=config_dict)
    if pipeline_cls is None:
        raise ValueError(f"Failed to resolve pipieline class for {config_dict}")

    init_dict, _, _ = pipeline_cls.extract_init_dict(config_dict)

    # Mirrors DiffusionPipeline.from_pretrained's component parsing. Keep this
    # close to upstream so diffusers bumps are easy to reconcile. Optional
    # components such as WanPipeline's transformer/transformer_2 must stay in
    # init_dict so they are instantiated below.
    _, optional_kwargs = DiffusionPipeline._get_signature_keys(pipeline_cls)
    init_kwargs = {
        k: init_dict.pop(k) for k in optional_kwargs if k in init_dict and k not in pipeline_cls._optional_components
    }

    # Mirrors from_pretrained's load_module: skip components saved as [null, null].
    init_dict = {k: v for k, v in init_dict.items() if v[0] is not None}

    diffusers_from_config = partial(_diffusers_from_config, transform=transform)
    transformer_from_config = partial(_transformers_from_config, transform=transform)
    with (
        patch.object(ModelMixin, "from_pretrained", classmethod(diffusers_from_config)),
        patch.object(PreTrainedModel, "from_pretrained", classmethod(transformer_from_config)),
    ):
        for name, (library_name, class_name) in init_dict.items():
            cls = simple_get_class_obj(library_name, class_name)

            # Use vendored config dir if available, otherwise upstream model
            if config_dir is not None and (config_dir / name).exists():
                init_kwargs[name] = cls.from_pretrained(config_dir / name)
            else:
                init_kwargs[name] = cls.from_pretrained(model_id, subfolder=name)

    pipe = pipeline_cls(**init_kwargs)
    pipe.to(torch.bfloat16).save_pretrained(model_dir)
    return model_dir


def get_vllm_config(model_path: str, trust_remote_code: bool):
    """Given a model path, create a vLLM config for it."""
    model_config = ModelConfig(
        model=model_path,
        tokenizer=model_path,
        trust_remote_code=trust_remote_code,
    )
    return VllmConfig(model_config=model_config)


def stub_vllm_parallel_state():
    """Create a mock parallel state for vLLM; this is needed in some
    tricky cases where models run through their own external libraries,
    and the easiest way to create a random tiny model is to initialize
    the vLLM component, which may contain modules requiring an initialized
    parallel state + vLLM config (e.g., Bagel)."""
    fake = MagicMock(
        rank_in_group=0,
        world_size=1,
        is_first_rank=True,
        is_last_rank=True,
    )
    return patch.multiple(ps, _TP=fake, _PP=fake)


def unfuse_packed_state_dict(
    sd: dict[str, torch.Tensor],
    packed_mapping: dict[str, list[str]],
) -> dict[str, torch.Tensor]:
    """Reverse packed_modules_mapping for vLLM modules back to their checkpoint format.

    NOTE: This is currently written assuming that the tiny model is written to use
    MHA, and not GQA.
    """
    out: dict[str, torch.Tensor] = {}
    seen_fused: set[str] = set()
    # longest first so "mlp_moe_gen.gate_up_proj" matches before "gate_up_proj"
    ordered = sorted(packed_mapping.items(), key=lambda kv: len(kv[0]), reverse=True)
    for key, val in sd.items():
        for fused, sources in ordered:
            sep = f".{fused}."
            if sep not in key:
                continue
            seen_fused.add(fused)
            prefix, _, param_type = key.rpartition(sep)
            for src, chunk in zip(sources, torch.chunk(val, len(sources), dim=0)):
                out[f"{prefix}.{src}.{param_type}"] = chunk
            break
        else:
            out[key] = val

    missing = set(packed_mapping) - seen_fused
    if missing:
        raise ValueError(f"packed_mapping entries had no matching keys: {missing}")
    return out


def map_vllm_weights_to_hf(
    sd: dict[str, torch.Tensor],
    model_cls: type,
) -> dict[str, torch.Tensor]:
    """Invert orig_to_new_prefix on model mappers; this requires
    that the weight mapper does not have any other truthy values
    in the dataclass and that orig_to_new_prefix is bijective.
    """

    mapper = getattr(model_cls, "hf_to_vllm_mapper")
    if mapper is None:
        raise ValueError(f"Model cls {model_cls} does not have a hf_to_vllm_mapper")

    prefix_mapping = mapper.orig_to_new_prefix
    # We need the actual mapping / to not drop the things that do not map here...
    # We only handle inverting
    is_unsupported = any(getattr(mapper, f.name) for f in fields(mapper) if f.name != "orig_to_new_prefix")
    if is_unsupported:
        raise NotImplementedError("weight remapping requires the mapper to only contain prefix mappings")

    rev_map = {value: key for key, value in prefix_mapping.items()}
    if len(rev_map) != len(prefix_mapping):
        raise ValueError("weight remapping currently requires the prefix map to be bijective")
    inverse_mapper = WeightsMapper(orig_to_new_prefix=rev_map)

    return inverse_mapper.apply_dict(sd)
