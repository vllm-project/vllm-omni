# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
import os
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator
from typing import Literal

import torch
from diffusers.loaders.lora_conversion_utils import (
    _convert_non_diffusers_qwen_lora_to_diffusers,
    _convert_non_diffusers_wan_lora_to_diffusers,
)
from safetensors.torch import load_file
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)

from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.utils.tf_utils import get_transformer_from_pipeline
from vllm_omni.transformers_utils.repo_utils import hf_api

logger = init_logger(__name__)

lora_convert_mapping: dict[str, Callable] = {
    "QwenImagePipeline": _convert_non_diffusers_qwen_lora_to_diffusers,
    "QwenImageEditPipeline": _convert_non_diffusers_qwen_lora_to_diffusers,
    "QwenImageEditPlusPipeline": _convert_non_diffusers_qwen_lora_to_diffusers,
    # 2.1's single-stream blocks keep the same leaf names the converter's
    # protected n-grams cover (`attn.to_q/to_k/to_v`, `img_mlp`, ...), so the
    # 2.0 converter applies. Non-diffusers LoRAs that target the fused `to_qkv`
    # projection are not supported (the converter would split it into `to.qkv`).
    "QwenImage21Pipeline": _convert_non_diffusers_qwen_lora_to_diffusers,
    "Wan22Pipeline": _convert_non_diffusers_wan_lora_to_diffusers,
    "Wan22I2VPipeline": _convert_non_diffusers_wan_lora_to_diffusers,
}


def get_converter_by_pipeline(pipeline):
    for pipeline_cls in pipeline.__class__.__mro__:
        converter = lora_convert_mapping.get(pipeline_cls.__name__)
        if converter is not None:
            return converter
    return None


def _lora_factors(
    state_dict: dict[str, torch.Tensor],
    a_key: str,
    b_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = state_dict[a_key], state_dict[b_key]
    if a.dtype != b.dtype or not a.is_floating_point():
        raise ValueError(f"LoRA weights {a_key!r} and {b_key!r} require the same floating-point dtype.")
    return a, b


def _lora_product(
    state_dict: dict[str, torch.Tensor],
    a_key: str,
    b_key: str,
    compute_device: torch.device | None,
) -> torch.Tensor:
    a, b = _lora_factors(state_dict, a_key, b_key)
    if compute_device is not None and compute_device.type != "cpu":
        a, b = a.to(compute_device), b.to(compute_device)
    return torch.matmul(b, a)


def _prepare_lora_delta(
    lora_state_dict,
    base_key: str,
    param_to_weight_names: dict[str, list[str]] | None = None,
    is_bias: bool = False,
    lora_a_suffix: str = "lora_A.weight",
    lora_b_suffix: str = "lora_B.weight",
    lora_bias_suffix: str = "bias",
    compute_device: torch.device | None = None,
):
    used_keys: set[str] = set()
    # stacked_params_mapping                       param_to_weight_names
    # [(".to_qkv", ".to_q.", "q")
    # (".to_qkv", ".to_k.", "k")  ========> {".to_qkv": [".to_q", ".to_k", ".to_v"]}
    # (".to_qkv", ".to_v.", "v")]

    # stacked_sd is to store packed parameter deltas (format: [str, list[torch.Tensor]])
    # example: {".to_qkv": [delta_q, delta_k, delta_v]}
    stacked_deltas = []
    is_stacked_param = False
    if param_to_weight_names is None:
        param_to_weight_names = defaultdict(list)
    for param_name, weight_names in param_to_weight_names.items():
        # Fused names can overlap by prefix (`.qkv_proj` is a substring of
        # `.qkv_proj_mot_gen`), and a substring match stacks both mappings into
        # one delta of twice the height.
        if not base_key.endswith(param_name):
            continue
        is_stacked_param = True
        # handle lora_a_key and lora_b_key together
        if is_bias:
            for weight_name in weight_names:
                lora_bias_key = f"{base_key.replace(param_name, weight_name)}.{lora_bias_suffix}"
                if lora_bias_key not in lora_state_dict:
                    return None, used_keys
                delta = lora_state_dict[lora_bias_key]
                if compute_device is not None and compute_device.type != "cpu":
                    delta = delta.to(compute_device)
                stacked_deltas.append(delta)
                used_keys.add(lora_bias_key)
        else:
            for weight_name in weight_names:
                lora_a_key = f"{base_key.replace(param_name, weight_name)}.{lora_a_suffix}"
                lora_b_key = lora_a_key.replace(lora_a_suffix, lora_b_suffix)
                if lora_a_key not in lora_state_dict or lora_b_key not in lora_state_dict:
                    return None, used_keys
                delta = _lora_product(lora_state_dict, lora_a_key, lora_b_key, compute_device)
                stacked_deltas.append(delta)
                used_keys.add(lora_a_key)
                used_keys.add(lora_b_key)
        break

    if is_stacked_param:
        return torch.concat(stacked_deltas), used_keys

    if is_bias:
        lora_bias_key = f"{base_key}.{lora_bias_suffix}"
        if lora_bias_key not in lora_state_dict:
            return None, used_keys
        used_keys.add(lora_bias_key)
        delta = lora_state_dict[lora_bias_key]
        if compute_device is not None and compute_device.type != "cpu":
            delta = delta.to(compute_device)
        return delta, used_keys

    lora_a_key = f"{base_key}.{lora_a_suffix}"
    lora_b_key = f"{base_key}.{lora_b_suffix}"
    if lora_a_key not in lora_state_dict or lora_b_key not in lora_state_dict:
        return None, used_keys
    delta = _lora_product(lora_state_dict, lora_a_key, lora_b_key, compute_device)
    used_keys.add(lora_a_key)
    used_keys.add(lora_b_key)
    return delta, used_keys


def _shard_lora_delta(delta: torch.Tensor, layer: torch.nn.Module, is_bias: bool) -> torch.Tensor:
    """Match an adapter's full delta to the linear layer's local TP partition."""
    if not isinstance(layer, (ColumnParallelLinear, RowParallelLinear)) or layer.tp_size == 1:
        return delta

    if isinstance(layer, RowParallelLinear):
        if delta.shape[0] != layer.output_size:
            raise ValueError(f"LoRA output size {delta.shape[0]} does not match layer output size {layer.output_size}.")
        # Row-parallel biases are replicated; only the weight's input is split.
        if is_bias:
            return delta
        if delta.shape[1] != layer.input_size:
            raise ValueError(f"LoRA input size {delta.shape[1]} does not match layer input size {layer.input_size}.")
        size = layer.input_size_per_partition
        return delta.narrow(1, layer.tp_rank * size, size)

    if isinstance(layer, QKVParallelLinear):
        output_sizes = [
            layer.total_num_heads * layer.head_size,
            layer.total_num_kv_heads * layer.head_size,
            layer.total_num_kv_heads * layer.v_head_size,
        ]
        shard_sizes = [
            layer.num_heads * layer.head_size,
            layer.num_kv_heads * layer.head_size,
            layer.num_kv_heads * layer.v_head_size,
        ]
        kv_rank = layer.tp_rank // layer.num_kv_head_replicas
        shard_ranks = [layer.tp_rank, kv_rank, kv_rank]
    else:
        output_sizes = layer.output_sizes if isinstance(layer, MergedColumnParallelLinear) else [layer.output_size]
        shard_sizes = layer.output_partition_sizes
        shard_ranks = [layer.tp_rank] * len(output_sizes)

    output_size = sum(output_sizes)
    if delta.shape[0] != output_size:
        raise ValueError(f"LoRA output size {delta.shape[0]} does not match layer output size {output_size}.")
    if not is_bias and delta.shape[1] != layer.input_size:
        raise ValueError(f"LoRA input size {delta.shape[1]} does not match layer input size {layer.input_size}.")

    # Packed projections must be sharded separately, then repacked locally.
    shards = [
        part.narrow(0, rank * size, size)
        for part, rank, size in zip(delta.split(output_sizes, dim=0), shard_ranks, shard_sizes, strict=True)
    ]
    return shards[0] if len(shards) == 1 else torch.cat(shards, dim=0)


def _resolve_lora_compute_device() -> torch.device | None:
    """Return the local accelerator device if actually usable, else None.

    get_local_device() may return cuda:N/npu:N even when no physical device is
    present, so probe with a tiny allocation before trusting the lookup.
    """
    try:
        dev = get_local_device()
        if dev.type != "cpu":
            torch.empty(1, device=dev)
            return dev
    except Exception:
        pass
    return None


def _load_lora_state_dict(
    pretrained_model_name_or_path: str,
    weights_name: str | None = None,
    use_safetensors: bool = True,
    subfolder: str | None = None,
    cache_dir: str | None = None,
    force_download: bool = False,
    local_files_only: bool | None = None,
):
    # first we try to load it from local disk
    if use_safetensors and pretrained_model_name_or_path.endswith(".safetensors"):
        return load_file(pretrained_model_name_or_path)

    if os.path.isdir(pretrained_model_name_or_path):
        model_file = pretrained_model_name_or_path
        if subfolder:
            model_file = os.path.join(model_file, subfolder)
        if weights_name is None:
            raise ValueError("weights_name is required when loading from a directory")
        model_file = os.path.join(model_file, weights_name)
        return load_file(model_file)

    # finally, we try to load it from the internet
    try:
        model_file = hf_api().hf_hub_download(
            pretrained_model_name_or_path,
            filename=weights_name,
            subfolder=subfolder,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
        )
        return load_file(model_file)
    except Exception as e:
        logger.error(f"Failed to download {weights_name} from {pretrained_model_name_or_path}: {e}")
        raise e


def _remap_state_dict_keys(sd, rules):
    """
    Remap keys in a state_dict by sequentially applying a list of substring substitution rules.

    This utility function transforms parameter names by applying a sequence of
    (old_substring, new_substring) pairs. For each key in the input dictionary,
    **all rules are evaluated in the given order**, and every rule whose
    `old_substring` is found within the current key triggers a replacement.
    Substitutions are cumulative: the key is updated after each match, and
    subsequent rules operate on the result of previous replacements.

    The order of rules matters; users are responsible for arranging them to
    achieve the desired final key. Keys that do not match any rule are copied
    unchanged.

    Args:
        sd (dict[str, Any]): Original state_dict mapping parameter names to tensors.
        rules (List[Tuple[str, str]]): A list of (old_substring, new_substring) pairs.
            Rules are applied sequentially, and **all matching rules are executed**.

    Returns:
        dict[str, Any]: A new state_dict with remapped keys. Values are unchanged.
    """
    new_sd = OrderedDict()
    for k, v in sd.items():
        new_key = k
        matched = False
        for p1, p2 in rules:
            if p1 not in k:
                continue
            new_key = new_key.replace(p1, p2)
            matched = True
        if matched:
            new_sd[new_key] = v
        else:
            new_sd[k] = v
    return new_sd


_DIFFUSION_MODEL_PREFIX = "diffusion_model."
_LEGACY_LORA_WEIGHT_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight")


def _partition_diffusion_model_lora_keys(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split ``diffusion_model.`` keys out of an otherwise diffusers state dict.

    A bare ``<module>.alpha`` rides with that pair only when the same module has no
    dotted A/B of its own. Both a prefixed and a bare alpha for one legacy module is
    ambiguous, so it raises instead of letting the converter keep whichever key it
    sees last.
    """
    legacy = {key: value for key, value in state_dict.items() if key.startswith(_DIFFUSION_MODEL_PREFIX)}
    if not legacy:
        return {}, state_dict

    bases: set[str] = set()
    for key in legacy:
        stripped = key.removeprefix(_DIFFUSION_MODEL_PREFIX)
        for suffix in _LEGACY_LORA_WEIGHT_SUFFIXES:
            if stripped.endswith(suffix):
                bases.add(stripped[: -len(suffix)])
                break

    for key, value in state_dict.items():
        if not key.endswith(".alpha") or key.startswith(_DIFFUSION_MODEL_PREFIX):
            continue
        base = key[: -len(".alpha")]
        dotted_owns_alpha = f"{base}.lora_A.weight" in state_dict and f"{base}.lora_B.weight" in state_dict
        if dotted_owns_alpha or base not in bases:
            continue
        prefixed_alpha = f"{_DIFFUSION_MODEL_PREFIX}{base}.alpha"
        if prefixed_alpha in legacy:
            raise ValueError(f"LoRA module {base!r} has both {prefixed_alpha!r} and {key!r}.")
        legacy[key] = value

    rest = {key: value for key, value in state_dict.items() if key not in legacy}
    return legacy, rest


def _diffusers_lora_scales(
    state_dict: dict[str, torch.Tensor], *, skip_unmatched: bool = False
) -> Iterator[tuple[str, float]]:
    for alpha_key in (key for key in state_dict if key.endswith(".alpha")):
        base_key = alpha_key[: -len(".alpha")]
        lora_a_key = f"{base_key}.lora_A.weight"
        lora_b_key = f"{base_key}.lora_B.weight"
        if lora_a_key not in state_dict or lora_b_key not in state_dict:
            if skip_unmatched:
                continue
            raise ValueError(f"LoRA alpha key {alpha_key!r} does not have matching lora_A and lora_B weights.")

        a = state_dict[lora_a_key]
        if not a.ndim or a.shape[0] == 0:
            raise ValueError(f"LoRA weight {lora_a_key!r} must have positive rank.")
        alpha = state_dict[alpha_key]
        if alpha.numel() != 1 or alpha.is_complex():
            raise ValueError(f"LoRA alpha key {alpha_key!r} must contain a single real value.")
        value = alpha.item()
        if not math.isfinite(value):
            raise ValueError(f"LoRA alpha key {alpha_key!r} must be finite.")
        yield base_key, value / a.shape[0]


def _apply_diffusers_lora_alpha_scaling(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fold Diffusers-format LoRA alpha values into their B matrices."""
    scaled_state_dict = dict(state_dict)
    for base, scale in _diffusers_lora_scales(state_dict):
        b_key = f"{base}.lora_B.weight"
        scaled_state_dict[b_key] = state_dict[b_key] * scale
        scaled_state_dict.pop(f"{base}.alpha")

    return scaled_state_dict


def _scale_wan_lora(state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], bool]:
    """Scale each B projection and report whether any layer needs a numerical check."""
    scaled = dict(state_dict)
    has_non_unit_scale = False
    for base, scale in _diffusers_lora_scales(state_dict, skip_unmatched=True):
        scaled.pop(f"{base}.alpha")
        if scale == 1:
            continue
        has_non_unit_scale = True
        a_key, b_key = f"{base}.lora_A.weight", f"{base}.lora_B.weight"
        a, b = _lora_factors(state_dict, a_key, b_key)
        dtype = torch.promote_types(a.dtype, torch.float32)
        scaled[a_key] = a.to(dtype)
        scaled[b_key] = b.to(dtype) * scale
        bias_key = f"{base}.lora_B.bias"
        if bias_key in state_dict:
            scaled[bias_key] = state_dict[bias_key].to(dtype) * scale
    return scaled, has_non_unit_scale


class LoraLoaderMixin:
    transformer_name = "transformer"

    # Set by the pipeline this mixin is combined with; annotated, not assigned.
    transformer: torch.nn.Module
    _lora_loaded: dict[str | None, dict[str, torch.Tensor]]
    _lora_is_fused: bool

    # Lazy initialization to avoid MRO issues: __init__ may not be called
    # when mixin with nn.Module
    @property
    def lora_loaded(self):
        if not hasattr(self, "_lora_loaded"):
            self._lora_loaded = {}
        return self._lora_loaded

    @lora_loaded.setter
    def lora_loaded(self, value):
        self._lora_loaded = value

    @property
    def lora_is_fused(self) -> bool:
        """True when LoRA weights are fused into base weights.

        Mixin loads are in-place fusions, so non-empty `_lora_loaded` implies fused.
        """
        return getattr(self, "_lora_is_fused", False) or bool(getattr(self, "_lora_loaded", None))

    @lora_is_fused.setter
    def lora_is_fused(self, value: bool):
        self._lora_is_fused = value

    @staticmethod
    def _apply_lora_to_module(
        state_dict: dict[str, torch.Tensor],
        module: torch.nn.Module,
        operation: Literal["check_shapes", "validate", "load", "unload"],
        prefix: str,
        lora_a_suffix: str = "lora_A.weight",
        lora_b_suffix: str = "lora_B.weight",
        lora_bias_suffix: str = "bias",
    ) -> set[str]:
        """Use the same packed and TP shapes for validation, fusion and removal."""
        checks: dict[torch.device, list[torch.Tensor]] = defaultdict(list)
        is_shape_check = operation == "check_shapes"
        accel_dev = None if is_shape_check else _resolve_lora_compute_device()
        layers = dict(module.named_modules(prefix=prefix))
        param_to_weight_names = defaultdict(list)
        if hasattr(module, "stacked_params_mapping"):
            for param_name, weight_name, _ in module.stacked_params_mapping:
                param_to_weight_names[param_name].append(weight_name)

        applied: set[str] = set()
        for name, param in module.named_parameters(prefix):
            base_key, _, suffix = name.rpartition(".")
            if suffix not in ("bias", "weight"):
                continue
            is_bias = suffix == "bias"
            compute_dev = param.device if param.device.type != "cpu" else accel_dev
            delta, used_keys = _prepare_lora_delta(
                state_dict,
                base_key,
                param_to_weight_names,
                is_bias,
                lora_a_suffix,
                lora_b_suffix,
                lora_bias_suffix,
                compute_device=torch.device("meta") if is_shape_check else compute_dev,
            )
            if delta is None:
                continue
            delta = _shard_lora_delta(delta, layers[base_key], is_bias)
            if delta.shape != param.shape:
                raise ValueError(
                    f"LoRA delta shape {tuple(delta.shape)} does not match parameter {name} shape {tuple(param.shape)}."
                )
            applied.update(used_keys)
            if is_shape_check:
                continue
            delta = delta.to(device=param.device, dtype=param.dtype)
            with torch.no_grad():
                if operation == "validate":
                    checks[param.device].append(torch.isfinite(param + delta).all())
                elif operation == "load":
                    param.add_(delta)
                else:
                    param.sub_(delta)
            del delta

        if operation in ("check_shapes", "validate"):
            if not all(torch.stack(flags).all().item() for flags in checks.values()):
                raise ValueError(f"LoRA would produce non-finite weights in {prefix}.")
            return applied
        for key in state_dict.keys() - applied:
            logger.warning(f"Missing {operation}ing lora key: {key}")
        logger.info(f"{len(applied)} lora keys {operation}ed for {module.__class__.__name__}.")
        return applied

    @classmethod
    def load_lora_into_module(
        cls,
        state_dict: dict[str, torch.Tensor],
        module: torch.nn.Module,
        prefix: str = "transformer",
        lora_a_suffix: str = "lora_A.weight",
        lora_b_suffix: str = "lora_B.weight",
        lora_bias_suffix: str = "bias",
    ) -> set[str]:
        return cls._apply_lora_to_module(
            state_dict, module, "load", prefix, lora_a_suffix, lora_b_suffix, lora_bias_suffix
        )

    @classmethod
    def unload_module_lora(
        cls,
        state_dict: dict[str, torch.Tensor],
        module: torch.nn.Module,
        prefix: str = "transformer",
        lora_a_suffix: str = "lora_A.weight",
        lora_b_suffix: str = "lora_B.weight",
        lora_bias_suffix: str = "bias",
    ) -> set[str]:
        return cls._apply_lora_to_module(
            state_dict, module, "unload", prefix, lora_a_suffix, lora_b_suffix, lora_bias_suffix
        )


class QwenImageLoraLoaderMixin(LoraLoaderMixin):
    def _prepare_lora_state_dict(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return _remap_state_dict_keys(state_dict, [(".to_out.0.", ".to_out.")])

    def load_lora_weights(
        self,
        pretrained_model_name_or_path_or_dict: str | dict[str, torch.Tensor],
        adapter_name: str | None = None,
    ):
        if adapter_name in self.lora_loaded:
            return

        if isinstance(pretrained_model_name_or_path_or_dict, dict):
            state_dict = pretrained_model_name_or_path_or_dict
        else:
            state_dict = _load_lora_state_dict(pretrained_model_name_or_path_or_dict)

        # Normalize PEFT's default adapter suffix before folding alpha into B.
        state_dict = _remap_state_dict_keys(
            state_dict,
            [(".lora_A.default.weight", ".lora_A.weight"), (".lora_B.default.weight", ".lora_B.weight")],
        )
        # ``diffusion_model.`` pairs stay out of the diffusers alpha fold. That fold matches
        # ``<module>.alpha`` to ``<module>.lora_A.weight`` and raises while the weights are
        # still prefixed. The converter strips the prefix and applies the alpha once.
        legacy, state_dict = _partition_diffusion_model_lora_keys(state_dict)
        converted: dict[str, torch.Tensor] = {}
        if legacy:
            converter = get_converter_by_pipeline(self)
            if converter is None:
                raise ValueError(f"Converter for Lora weights not found for {self.__class__.__name__}")
            converted = converter({k.removeprefix("transformer."): v for k, v in legacy.items()})

        has_alpha = any(k.endswith(".alpha") for k in state_dict)
        is_non_diffusers_format = any(k.startswith("diffusion_model.") for k in state_dict)
        is_diffusers_lora_format = any(k.endswith(".lora_A.weight") for k in state_dict)
        has_unprefixed_keys = any(not k.startswith("transformer.") for k in state_dict)
        if has_alpha and is_diffusers_lora_format:
            state_dict = _apply_diffusers_lora_alpha_scaling(state_dict)

        # The legacy converter only understands non-diffusers layouts. Already-dotted
        # diffusers keys (including a `.default` suffix normalized above) only need the
        # module prefix, for both the A/B pair and the bias of the same target. Sending
        # the whole dict through the converter drops other tensors, such as a bias delta,
        # and raises before any fusion.
        if is_non_diffusers_format or (has_alpha and not is_diffusers_lora_format):
            converter = get_converter_by_pipeline(self)
            if converter is None:
                raise ValueError(f"Converter for Lora weights not found for {self.__class__.__name__}")

            # The converter adds the transformer prefix itself.
            state_dict = converter({k.removeprefix("transformer."): v for k, v in state_dict.items()})
        else:
            # Flattened legacy module names (`lora_unet_*`) keep the `.lora_A.weight`
            # suffix of diffusers keys, so they are routed to the converter by name,
            # separately from the dotted keys in the same state dict.
            flattened = {k: v for k, v in state_dict.items() if k.startswith("lora_unet_")}
            if flattened:
                converter = get_converter_by_pipeline(self)
                if converter is None:
                    raise ValueError(f"Converter for Lora weights not found for {self.__class__.__name__}")

                flattened_converted = converter(flattened)
                state_dict = {k: v for k, v in state_dict.items() if k not in flattened}
                state_dict = {
                    k if k.startswith("transformer.") else f"transformer.{k}": v for k, v in state_dict.items()
                }
                state_dict.update(flattened_converted)
            elif has_unprefixed_keys:
                state_dict = {
                    k if k.startswith("transformer.") else f"transformer.{k}": v for k, v in state_dict.items()
                }

        state_dict.update(converted)
        state_dict = self._prepare_lora_state_dict(state_dict)

        loaded_keys = self.load_lora_into_module(
            state_dict,
            self.transformer,
            prefix=self.transformer_name,
        )
        if not loaded_keys:
            raise ValueError(
                f"No LoRA weights matched {self.__class__.__name__}. Check the adapter's keys and target model."
            )

        self.lora_loaded[adapter_name] = state_dict

    def unload_lora_weights(self, adapter_name: str):
        if adapter_name not in self.lora_loaded:
            return

        state_dict = self.lora_loaded[adapter_name]

        transformer = get_transformer_from_pipeline(self)
        self.unload_module_lora(state_dict, transformer, prefix=self.transformer_name)

        del self.lora_loaded[adapter_name]


class WanLoraLoaderMixin(LoraLoaderMixin):
    transformer_2_name = "transformer_2"
    has_transformer_2: bool

    def load_lora_weights(
        self,
        pretrained_model_name_or_path: str | list[str],
        adapter_name: str | None = None,
    ):
        """Load LoRA weights into the pipeline's transformer(s).

        Args:
            pretrained_model_name_or_path: Path(s) to concrete .safetensors LoRA files.
                - str: a single .safetensors file. Only valid for Wan2.1
                  (single-transformer pipelines).
                - list[str]: one file per transformer, matched **by position** to
                  [transformer, transformer_2]. Required for Wan2.2 MoE.
            adapter_name: Name to register the adapter under.
        """
        if adapter_name in self.lora_loaded:
            return

        # Normalize to list[(lora_path, target_module_name)].
        lora_paths = None
        if isinstance(pretrained_model_name_or_path, str):
            lora_paths = [pretrained_model_name_or_path]
        else:
            lora_paths = list(pretrained_model_name_or_path)

        target_modules = (
            [self.transformer_name, self.transformer_2_name] if self.has_transformer_2 else [self.transformer_name]
        )
        if len(lora_paths) != len(target_modules):
            raise ValueError(
                f"{self.__class__.__name__} expects {len(target_modules)} LoRA file(s) "
                f"(target_modules={target_modules}, paths={lora_paths}), got {len(lora_paths)}. Pass a list of concrete "  # noqa
                f".safetensors files, one per transformer."
            )

        prepared_adapters = []
        for lora_path, target_module_name in zip(lora_paths, target_modules):
            module = get_transformer_from_pipeline(self, transformer_name=target_module_name)
            if module is None:
                logger.warning(
                    f"Skip LoRA {lora_path}: target module '{target_module_name}' "
                    f"is not loaded in pipeline {self.__class__.__name__} "
                    f"(e.g. disabled by boundary_ratio)."
                )
                continue

            state_dict = _load_lora_state_dict(lora_path)
            is_non_diffusers_format = any(k.startswith("diffusion_model.") for k in state_dict)
            has_non_unit_scale = False
            if is_non_diffusers_format:
                converter = get_converter_by_pipeline(self)
                if converter is None:
                    raise ValueError(f"Converter for Lora weights not found for {self.__class__.__name__}")

                state_dict = converter(state_dict)
            elif any(k.endswith(".alpha") for k in state_dict):
                state_dict, has_non_unit_scale = _scale_wan_lora(state_dict)

            state_dict = _remap_state_dict_keys(
                state_dict,
                [
                    (".ffn.net.0.", ".ffn.net_0."),
                    (".ffn.net.2.", ".ffn.net_2."),
                    (
                        ".to_out.0.",
                        ".to_out.",
                    ),
                    # '.bias_B.bias' is a horrible name in diffuser's.
                    # So we remap it to '.bias'
                    (".lora_B.bias", ".bias"),
                ],
            )

            self._apply_lora_to_module(
                state_dict, module, "validate" if has_non_unit_scale else "check_shapes", self.transformer_name
            )
            prepared_adapters.append((target_module_name, module, state_dict))

        module_to_lora_sd = {}
        for target_module_name, module, state_dict in prepared_adapters:
            self.load_lora_into_module(state_dict, module, prefix=self.transformer_name, lora_bias_suffix="bias")
            module_to_lora_sd[target_module_name] = state_dict

        self.lora_loaded[adapter_name] = module_to_lora_sd

    def unload_lora_weights(self, adapter_name: str):
        if adapter_name not in self.lora_loaded:
            return

        module_to_lora_sd = self.lora_loaded[adapter_name]
        for module_name, lora_sd in module_to_lora_sd.items():
            module = get_transformer_from_pipeline(self, transformer_name=module_name)
            self.unload_module_lora(lora_sd, module, prefix=self.transformer_name)

        del self.lora_loaded[adapter_name]
