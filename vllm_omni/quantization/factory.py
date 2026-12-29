# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Factory for building quantization configs.

build_quant_config() delegates to vLLM's quantization registry.
Out-of-tree integrations can register Omni-specific builders with
register_quantization_override().
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any

from vllm.logger import init_logger


# ---------------------------------------------------------------------------
# Stub the ``humming`` package so that vLLM's lazy import inside
# ``get_quantization_config()`` (which unconditionally does
# ``from .humming import HummingConfig``) does not crash when the real
# ``humming`` wheel is not installed.  Only populate the bare-minimum
# names that ``humming.py`` accesses at module level. The stubs are installed
# only while resolving a vLLM quantization class, then removed from sys.modules.
# ---------------------------------------------------------------------------
def _register_humming_stubs() -> dict[str, ModuleType]:
    """Register stub ``humming`` sub-modules so that the optional
    humming quantization backend can be imported without the real wheel."""
    if "humming" in sys.modules:
        return {}  # already present (real or stub)

    # --- sub-modules ---
    submodules: dict[str, tuple[str, ...]] = {
        "humming": (),
        "humming.config": ("GemmType",),
        "humming.dtypes": ("DataType",),
        "humming.layer": ("HummingLayerMeta", "HummingMethod"),
        "humming.schema": (
            "BaseInputSchema",
            "BaseWeightSchema",
            "HummingInputSchema",
            "HummingWeightSchema",
        ),
        "humming.utils": (),
        "humming.utils.weight": ("quantize_weight",),
    }

    registry: dict[str, ModuleType] = {}
    for name, attrs in submodules.items():
        mod = ModuleType(name)
        for attr in attrs:
            setattr(mod, attr, type(attr, (), {}))
        registry[name] = mod

    # wire parent references
    setattr(registry["humming"], "config", registry["humming.config"])
    setattr(registry["humming"], "dtypes", registry["humming.dtypes"])
    setattr(registry["humming"], "layer", registry["humming.layer"])
    setattr(registry["humming"], "schema", registry["humming.schema"])
    setattr(registry["humming"], "utils", registry["humming.utils"])
    setattr(registry["humming.utils"], "weight", registry["humming.utils.weight"])

    for name, mod in registry.items():
        sys.modules[name] = mod

    return registry


from vllm.model_executor.layers.quantization import (  # noqa: E402
    QUANTIZATION_METHODS,
)
from vllm.model_executor.layers.quantization import (  # noqa: E402
    get_quantization_config as _get_vllm_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import (  # noqa: E402
    QuantizationConfig,
)

from .component_config import ComponentQuantizationConfig  # noqa: E402

logger = init_logger(__name__)


def _get_quantization_config(method: str) -> type[QuantizationConfig]:
    """Resolve a vLLM quantization class without leaking placeholder modules."""
    stubs = _register_humming_stubs()
    try:
        return _get_vllm_quantization_config(method)
    finally:
        for name, module in reversed(tuple(stubs.items())):
            if sys.modules.get(name) is module:
                del sys.modules[name]


def _build_fp8(**kw: Any) -> QuantizationConfig:
    if kw.get("online_block_size") is not None:
        if kw.get("weight_scheme") is not None:
            raise ValueError("online_block_size requires ordinary BF16/FP16 checkpoint weights")
        from .fp8_config import DiffusionFp8Config

        return DiffusionFp8Config(**kw)
    if kw.get("weight_scheme") == "per_channel":
        from .fp8_config import SerializedPerChannelFp8Config

        return SerializedPerChannelFp8Config.from_config(kw)
    if kw.get("is_checkpoint_fp8_serialized", False):
        from vllm.model_executor.layers.quantization.fp8 import Fp8Config

        return Fp8Config(**kw)
    from .fp8_config import DiffusionFp8Config

    return DiffusionFp8Config(**kw)


def _build_int8(**kw: Any) -> QuantizationConfig:
    """Lazy import for Int8 diffusion config (supports CUDA + NPU)."""
    from .int8_config import DiffusionInt8Config

    return DiffusionInt8Config(**kw)


def _build_convrot_int8(**kw: Any) -> QuantizationConfig:
    """Lazy import for ConvRot rotated W8A8 diffusion config (CUDA only)."""
    from .convrot_config import DiffusionConvRotInt8Config

    return DiffusionConvRotInt8Config(**kw)


def _build_convrot_int4(**kw: Any) -> QuantizationConfig:
    """Lazy import for ConvRot rotated W4A4 (+ optional INT8 layers) diffusion config (CUDA only)."""
    from .convrot_config import DiffusionConvRotInt4Config

    return DiffusionConvRotInt4Config(**kw)


def _build_bitsandbytes(**kw: Any) -> QuantizationConfig:
    """Lazy import for BitsAndBytes 4-bit diffusion config (CUDA only)."""
    from .bitsandbytes_config import DiffusionBitsAndBytesConfig

    return DiffusionBitsAndBytesConfig(**kw)


def _build_mxfp8(**kw: Any) -> QuantizationConfig:
    """Lazy import for the platform-dispatched W8A8 MXFP8 diffusion config."""
    from .mxfp8_config import DiffusionMXFP8Config

    return DiffusionMXFP8Config(**kw)


def _build_mxfp4(**kw: Any) -> QuantizationConfig:
    """Lazy import for W4A4 MXFP4 diffusion config (NPU only)."""
    from .mxfp4_config import DiffusionMXFP4Config

    return DiffusionMXFP4Config(**kw)


def _set_fouroversix_recipe(kw: dict[str, Any]) -> None:
    """Expand the shortcut without overwriting an explicit conflicting weight recipe."""
    if kw.setdefault("mxfp4_recipe", "fouroversix") != "fouroversix":
        raise ValueError("mxfp4_fouroversix requires mxfp4_recipe='fouroversix'")


def _build_mxfp4_fouroversix(**kw: Any) -> QuantizationConfig:
    """Build the single-scale config with the FourOverSix weight recipe."""
    _set_fouroversix_recipe(kw)
    return _build_mxfp4(**kw)


def _build_mxfp4_fake(**kw: Any) -> QuantizationConfig:
    from .mxfp4_fake_config import DiffusionMXFP4FakeConfig

    return DiffusionMXFP4FakeConfig(**kw)


def _build_mxfp4_dualscale(**kw: Any) -> QuantizationConfig:
    """Lazy import for MXFP4 DualScale + BF16 mixed diffusion config (NPU only).

    Offline mode (is_checkpoint_serialized=True):
        ignored_layers from config.json marks interleaved BF16 fallback layers.
        All other linear layers use W4A4 MXFP4 DualScale.

    Online mode (is_checkpoint_serialized=False):
        num_bf16_fallback_layers leading transformer blocks use BF16 original weights
        (default 5 when not specified). Remaining blocks use W4A4 MXFP4 DualScale online.
    """
    from .mxfp4_config import DiffusionMXFP4DualScaleMixedConfig

    return DiffusionMXFP4DualScaleMixedConfig(**kw)


def _build_svdquant(**kw: Any) -> QuantizationConfig:
    """Build the serialized SVDQuant diffusion checkpoint loader."""
    from .svdquant_config import DiffusionSVDQuantConfig

    return DiffusionSVDQuantConfig.from_config(kw)


def _build_inc(**kw: Any) -> QuantizationConfig:
    """Lazy import for INC/AutoRound config with checkpoint kwarg normalization."""
    from .inc_config import OmniINCConfig

    # Map checkpoint key 'bits' to INCConfig's 'weight_bits'
    if "bits" in kw and "weight_bits" not in kw:
        kw["weight_bits"] = kw.pop("bits")

    # Filter to only valid INCConfig params
    valid = set(inspect.signature(OmniINCConfig.__init__).parameters) - {"self"}
    filtered = {k: v for k, v in kw.items() if k in valid}
    return OmniINCConfig(**filtered)


def _build_torchao(**kw: Any) -> QuantizationConfig:
    """Build a TorchAO runtime or serialized-checkpoint config."""
    from vllm.model_executor.layers.quantization.torchao import TorchAOConfig

    if "quant_type" in kw:
        return TorchAOConfig.from_config({**kw, "quant_method": "torchao"})
    return TorchAOConfig(**kw)


def _build_torchao_float8_weight_only(**kw: Any) -> QuantizationConfig:
    """Build the serialized TorchAO FP8 weight-only checkpoint config."""
    from torchao.quantization import Float8WeightOnlyConfig

    return _build_torchao(
        torchao_config=Float8WeightOnlyConfig(
            set_inductor_config=False,
        ),
        is_checkpoint_torchao_serialized=True,
    )


_OVERRIDES: dict[str, Callable[..., QuantizationConfig]] = {
    "fp8": _build_fp8,
    "int8": _build_int8,
    "convrot_int8": _build_convrot_int8,
    "convrot_int4": _build_convrot_int4,
    "bitsandbytes": _build_bitsandbytes,
    "mxfp8": _build_mxfp8,
    "mxfp4": _build_mxfp4,
    "mxfp4_fouroversix": _build_mxfp4_fouroversix,
    "mxfp4_fake": _build_mxfp4_fake,
    "mxfp4_dualscale": _build_mxfp4_dualscale,
    "svdquant": _build_svdquant,
    "inc": _build_inc,
    "auto-round": _build_inc,
    "auto_round": _build_inc,
    "torchao": _build_torchao,
    "torchao_float8_weight_only": _build_torchao_float8_weight_only,
}


def _compute_supported_quantization_methods() -> list[str]:
    return list(dict.fromkeys(QUANTIZATION_METHODS + list(_OVERRIDES.keys())))


SUPPORTED_QUANTIZATION_METHODS: list[str] = _compute_supported_quantization_methods()


def _refresh_registered_methods() -> None:
    SUPPORTED_QUANTIZATION_METHODS[:] = _compute_supported_quantization_methods()
    global _CACHED_ALIAS_MAP
    _CACHED_ALIAS_MAP = None


def register_quantization_override(method: str, builder: Callable[..., QuantizationConfig]) -> None:
    """Register an Omni-specific quantization config builder."""
    _OVERRIDES[_normalize_method_name(method)] = builder
    _refresh_registered_methods()


def _build_reverse_alias_map() -> dict[str, str]:
    """Build a mapping from normalized method aliases to canonical names.

    All keys in _OVERRIDES that share the same builder function are considered
    aliases of each other. The canonical name is the first key (in definition
    order) that maps to a given builder — i.e. the one returned by
    builder().get_name().
    """
    builder_to_first_key: dict[Callable[..., QuantizationConfig], str] = {}
    for key in _OVERRIDES:
        builder = _OVERRIDES[key]
        if builder not in builder_to_first_key:
            builder_to_first_key[builder] = key

    result: dict[str, str] = {}
    for key, builder in _OVERRIDES.items():
        canonical = builder_to_first_key[builder]
        result[key.lower().replace("-", "_")] = canonical
    return result


_CACHED_ALIAS_MAP: dict[str, str] | None = None


def _normalize_quant_method_alias(method: str | None) -> str | None:
    """Map a method name (or any of its aliases) to its canonical internal name.
    Returns the input unchanged if it is not a known alias.
    """
    if method is None:
        return None
    global _CACHED_ALIAS_MAP
    if _CACHED_ALIAS_MAP is None:
        _CACHED_ALIAS_MAP = _build_reverse_alias_map()
    normalized = method.lower().replace("-", "_")
    return _CACHED_ALIAS_MAP.get(normalized, normalized)


_MODEL_OPT_METHODS = {
    "modelopt",
    "modelopt_fp4",
    "modelopt_mixed",
}
_MODEL_OPT_FP8_ALGOS = {
    "FP8",
    "FP8_PER_CHANNEL_PER_TOKEN",
}
_MODEL_OPT_NVFP4_ALGOS = {
    "NVFP4",
}
_MODEL_OPT_MIXED_ALGOS = {
    "MIXED_PRECISION",
}


def _normalize_method_name(method: Any) -> str:
    return str(method).lower().replace("-", "_")


def _detect_modelopt_method(config: Mapping[str, Any]) -> str | None:
    quantization = config.get("quantization")
    if isinstance(quantization, Mapping):
        quant_algo = str(quantization.get("quant_algo", "")).upper()
    else:
        quant_algo = str(config.get("quant_algo", "")).upper()

    method = config.get("method", config.get("quant_method"))
    normalized_method = _normalize_method_name(method) if method is not None else None

    producer = config.get("producer")
    is_modelopt_config = normalized_method in _MODEL_OPT_METHODS or (
        isinstance(producer, Mapping) and str(producer.get("name", "")).lower() == "modelopt"
    )

    if not is_modelopt_config:
        return None

    if quant_algo:
        if quant_algo in _MODEL_OPT_FP8_ALGOS:
            return "modelopt"
        if quant_algo in _MODEL_OPT_NVFP4_ALGOS:
            return "modelopt_fp4"
        if quant_algo in _MODEL_OPT_MIXED_ALGOS:
            return "modelopt_mixed"
        return None

    if method is not None:
        if normalized_method in _MODEL_OPT_METHODS:
            return normalized_method

    return None


def _build_modelopt_from_config(method: str, config: Mapping[str, Any]) -> QuantizationConfig:
    config_cls = _get_quantization_config(method)
    normalized_config = dict(config)
    normalized_config.setdefault("quant_method", method)
    return config_cls.from_config(normalized_config)


def _is_mxfp4_spec(spec: Mapping[str, Any]) -> bool:
    """Limit dual-key checks to single-scale MXFP4 and its recipe shortcut."""
    return bool(spec.get("is_checkpoint_mxfp4_serialized")) or any(
        _normalize_method_name(spec.get(key)) in ("mxfp4", "mxfp4_fouroversix") for key in ("method", "quant_method")
    )


def _pop_method_name(spec: dict[str, Any]) -> str | None:
    if spec.get("method") is not None and "quant_method" in spec and _is_mxfp4_spec(spec):
        if _normalize_method_name(spec.pop("quant_method")) != _normalize_method_name(spec["method"]):
            raise ValueError("Conflicting method and quant_method for MXFP4")
    method = spec.pop("method", None)
    if method is None:
        method = spec.pop("quant_method", None)
    return method


def _build_from_method_and_config(method: str, config: Mapping[str, Any]) -> QuantizationConfig:
    normalized_config = {"quant_method": method, **config}
    modelopt_method = _detect_modelopt_method(normalized_config)
    if modelopt_method is not None:
        return _build_modelopt_from_config(modelopt_method, normalized_config)
    return _build_single(method, **config)


def _build_single(method: str, **kwargs: Any) -> QuantizationConfig:
    """Build a single QuantizationConfig by method name.

    Resolution: _OVERRIDES first, then vLLM registry via from_config().
    """
    method = _normalize_method_name(method)

    if method in _OVERRIDES:
        return _OVERRIDES[method](**kwargs)

    if method not in QUANTIZATION_METHODS:
        raise ValueError(f"Unknown quantization method: {method!r}. Supported: {SUPPORTED_QUANTIZATION_METHODS}")

    config_cls = _get_quantization_config(method)

    from vllm.config.quantization import resolve_quantization_config
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

    if config_cls is OnlineQuantizationConfig:
        if "args" in kwargs:
            return config_cls(**kwargs)
        args = resolve_quantization_config(method, kwargs or None)
        if args is None:
            raise ValueError("Online quantization requires quantization config arguments")
        return config_cls(args)

    try:
        return config_cls(**kwargs)
    except TypeError:
        sig = inspect.signature(config_cls.__init__)
        raise TypeError(
            f"Cannot instantiate {config_cls.__name__} with kwargs {kwargs}. Expected signature: {sig}"
        ) from None


def _is_per_component_dict(spec: dict[str, Any]) -> bool:
    """Check if a dict describes per-component quantization.

    A per-component dict has no "method" / "quant_method" key and all values are
    str, dict, or None. To avoid misdetecting a flat config with
    all-string values (e.g. {"activation_scheme": "static"}), we
    require at least one value to be None or a dict with "method" /
    "quant_method".
    """
    if "method" in spec or "quant_method" in spec:
        return False
    if not all(isinstance(v, (dict, str, type(None))) for v in spec.values()):
        return False
    return any(v is None or (isinstance(v, dict) and ("method" in v or "quant_method" in v)) for v in spec.values())


def _build_component_config(spec: dict[str, Any]) -> ComponentQuantizationConfig:
    """Build ComponentQuantizationConfig from a per-component dict."""
    component_configs: dict[str, QuantizationConfig | None] = {}
    default_config: QuantizationConfig | None = None

    for prefix, value in spec.items():
        if value is None:
            config = None
        elif isinstance(value, str):
            config = _build_single(value)
        elif isinstance(value, dict):
            value = dict(value)  # avoid mutating caller's dict
            method = _pop_method_name(value)
            if method is None:
                raise ValueError(f"Component '{prefix}' config dict must have a 'method' or 'quant_method' key")
            config = _build_from_method_and_config(method, value)
        else:
            raise TypeError(f"Component '{prefix}' config must be str, dict, or None, got {type(value).__name__}")

        if prefix == "default":
            default_config = config
        else:
            component_configs[prefix] = config

    logger.info(
        "Per-component quantization: %s",
        {k: (v.get_name() if v else None) for k, v in component_configs.items()},
    )
    return ComponentQuantizationConfig(component_configs, default_config)


def build_quant_config(
    spec: str | dict[str, Any] | QuantizationConfig | None,
    **kwargs: Any,
) -> QuantizationConfig | None:
    """Build a quantization config from a flexible specification.

    Args:
        spec: None/"none", method name str, dict with "method" key,
              vLLM online config dict, per-component dict, or QuantizationConfig passthrough.
        **kwargs: Extra params merged with dict spec.
    """
    if spec is None:
        return None

    if isinstance(spec, QuantizationConfig):
        return spec

    if isinstance(spec, str):
        if spec.lower() == "none":
            return None
        logger.info("Building quantization config: %s", spec)
        return _build_single(spec, **kwargs)

    if isinstance(spec, Mapping):
        spec = dict(spec)

        per_component = _is_per_component_dict(spec)
        if (
            spec
            and spec.keys() <= {"linear", "moe", "ignore", "targets"}
            and (
                not per_component
                or any(
                    isinstance(value, Mapping) and not ({"method", "quant_method"} & value.keys())
                    for value in spec.values()
                )
            )
        ):
            from vllm.config.quantization import resolve_quantization_config
            from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

            args = resolve_quantization_config(None, {**spec, **kwargs})
            assert args is not None
            return OnlineQuantizationConfig(args)

        if per_component:
            return _build_component_config(spec)

        modelopt_method = _detect_modelopt_method(spec)
        if modelopt_method is not None:
            logger.info("Building quantization config: %s", modelopt_method)
            return _build_modelopt_from_config(modelopt_method, spec)

        method = _pop_method_name(spec)
        if method is None:
            raise ValueError(
                "Dict quantization config must have a 'method' or 'quant_method' key, use vLLM online "
                "quantization fields, or be a per-component config with component prefixes as keys."
            )
        merged = {**spec, **kwargs}
        logger.info("Building quantization config: %s", method)
        return _build_from_method_and_config(method, merged)

    raise TypeError(f"quantization config must be str, dict, QuantizationConfig, or None, got {type(spec).__name__}")


def _disk_marks_serialized(qc_kwargs: dict[str, Any], quant_config: object) -> bool:
    """Return True when config.json says serialized but the active quant_config does not.

    Matches any flag following the is_checkpoint_*_serialized naming convention,
    so new quant methods don't require updating an explicit allowlist.
    """
    for key, val in qc_kwargs.items():
        if key.startswith("is_checkpoint_") and key.endswith("_serialized"):
            if val and hasattr(quant_config, key) and not getattr(quant_config, key):
                return True
    return False


_MXFP4_SERIALIZED_FLAGS = {
    "mxfp4": "is_checkpoint_mxfp4_serialized",
    "mxfp4_dualscale": "is_checkpoint_serialized",
}


def _normalize_serialized_mxfp4_layer_policy(qc_method: str, qc_kwargs: dict[str, Any]) -> None:
    """Canonicalize the BF16 layer policy owned by serialized MXFP4 metadata.

    A serialized checkpoint config is a complete storage contract: an omitted
    layer list means no explicit BF16 layers. Method-only online metadata does
    not carry that contract and must leave caller-provided layer policy intact.
    """
    method = _normalize_quant_method_alias(qc_method)
    if method is None:
        return
    serialized_flag = _MXFP4_SERIALIZED_FLAGS.get(method)
    if serialized_flag is None or not qc_kwargs.get(serialized_flag):
        return

    ignored_layers = qc_kwargs.get("ignored_layers")
    if not ignored_layers:
        ignored_layers = qc_kwargs.get("modules_to_not_convert")
    qc_kwargs["ignored_layers"] = ignored_layers or []
    qc_kwargs.pop("modules_to_not_convert", None)


def resolve_quant_config_from_disk(
    quant_config: QuantizationConfig | None,
    disk_qc: dict[str, Any] | str | None,
) -> QuantizationConfig | None:
    """Reconcile an active quant_config against quantization_config from a transformer's config.json.

    Used when loading individual transformer blocks that each have their own config.json
    (e.g. cascade models with separate transformer and transformer_2 directories).

    Rules:
      - disk_qc is None: return quant_config unchanged.
      - quant_config is None: auto-detect from disk_qc (full build).
      - Methods mismatch: raise ValueError — prevents silent weight corruption.
      - Disk marks serialized but quant_config is online: rebuild from disk.
      - Serialized MXFP4 metadata owns the complete BF16 layer policy; omitted
        ignored_layers means the checkpoint default (no explicit BF16 layers).
      - Method-only metadata carries no storage policy and preserves caller
        ignored_layers and runtime fallback policies.
    """
    if disk_qc is None:
        return quant_config

    if isinstance(disk_qc, str):
        qc_method = disk_qc
        qc_kwargs: dict[str, Any] = {}
    elif isinstance(disk_qc, Mapping) and _is_mxfp4_spec(disk_qc):
        qc_kwargs = dict(disk_qc)
        method = _pop_method_name(qc_kwargs)
        if method is None:
            raise ValueError("Serialized MXFP4 requires method or quant_method")
        qc_method = method
    else:
        if not isinstance(disk_qc, Mapping) or "quant_method" not in disk_qc:
            return quant_config
        qc_method = disk_qc["quant_method"]
        qc_kwargs = {k: v for k, v in disk_qc.items() if k != "quant_method"}

    if _normalize_method_name(qc_method) == "mxfp4_fouroversix":
        _set_fouroversix_recipe(qc_kwargs)
        qc_method = "mxfp4"
    _normalize_serialized_mxfp4_layer_policy(qc_method, qc_kwargs)

    if quant_config is None:
        logger.info(
            "Auto-detected quantization from config.json: method=%s kwargs=%s",
            qc_method,
            qc_kwargs,
        )
        return build_quant_config(qc_method, **qc_kwargs)

    active_method = _normalize_quant_method_alias(quant_config.get_name())
    disk_method = _normalize_quant_method_alias(qc_method)
    if active_method != disk_method:
        raise ValueError(
            f"Checkpoint config.json declares quant_method={qc_method!r} but the "
            f"active quantization config is {quant_config.get_name()!r}. "
            "Pass a matching --quantization flag or omit it for auto-detection."
        )

    if isinstance(disk_qc, str) and not qc_kwargs:
        return quant_config

    rebuild_mxfp4 = False
    if active_method == "mxfp4" and qc_kwargs.get("is_checkpoint_mxfp4_serialized"):
        from .mxfp4_config import DiffusionMXFP4Config

        if isinstance(quant_config, DiffusionMXFP4Config):
            rebuild_mxfp4 = quant_config.reconcile_serialized_policy(qc_kwargs)

    # Serialized checkpoint metadata owns storage and BF16 layer routing. The
    # active config owns runtime step/layer policies, including explicit empty
    # lists. Preserve them when each cascade transformer rebuilds from disk.
    for policy in ("w4a8_fallback_steps", "w4a8_fallback_layers"):
        if hasattr(quant_config, policy):
            qc_kwargs[policy] = list(getattr(quant_config, policy))
    if active_method == "mxfp4" and hasattr(quant_config, "mxfp4_recipe"):
        recipe = quant_config.mxfp4_recipe
        disk_recipe = qc_kwargs.get("mxfp4_recipe", recipe)
        if disk_recipe != recipe:
            raise ValueError(
                f"Checkpoint mxfp4_recipe={disk_recipe!r} conflicts with the active mxfp4_recipe={recipe!r}. "
                "Use a matching recipe or omit the runtime configuration for auto-detection."
            )
        qc_kwargs["mxfp4_recipe"] = recipe
        if hasattr(quant_config, "mxfp4_activation_recipe"):
            qc_kwargs["mxfp4_activation_recipe"] = quant_config.mxfp4_activation_recipe
    if hasattr(quant_config, "mxfp4_scale_alg"):
        # Runtime activation policy is independent of how offline W4 was made.
        qc_kwargs["mxfp4_scale_alg"] = quant_config.mxfp4_scale_alg
    if hasattr(quant_config, "require_smooth_scale"):
        disk_requires_smooth = qc_kwargs.get("require_smooth_scale", False)
        if not isinstance(disk_requires_smooth, bool):
            raise ValueError("require_smooth_scale must be a boolean")
        # Either a calibrated checkpoint or an explicit caller can require
        # Smooth. Per-expert rebuilds must never weaken that requirement.
        qc_kwargs["require_smooth_scale"] = quant_config.require_smooth_scale or disk_requires_smooth

    disk_marks_serialized = _disk_marks_serialized(qc_kwargs, quant_config)
    if (
        not disk_marks_serialized
        and qc_kwargs.get("weight_block_size") is None
        and getattr(quant_config, "online_block_size", None) is not None
    ):
        qc_kwargs["online_block_size"] = quant_config.online_block_size

    if disk_marks_serialized:
        logger.info(
            "config.json marks checkpoint as serialized; switching to offline %s mode.",
            qc_method,
        )
        return build_quant_config(qc_method, **qc_kwargs)

    if rebuild_mxfp4:
        logger.info("Rebuilding MXFP4 quant_config from serialized checkpoint metadata.")
        return build_quant_config(qc_method, **qc_kwargs)

    if (
        "require_smooth_scale" in qc_kwargs
        and hasattr(quant_config, "require_smooth_scale")
        and qc_kwargs["require_smooth_scale"] != quant_config.require_smooth_scale
    ):
        logger.info("config.json Smooth requirement differs from active config; rebuilding quant_config.")
        return build_quant_config(qc_method, **qc_kwargs)

    # AutoRound MXFP checkpoints use data_type="mx_fp" instead of
    # is_checkpoint_*_serialized; rebuild so the offline MXFP4/MXFP8 path is
    # selected according to the checkpoint's bit width.
    if qc_kwargs.get("data_type") == "mx_fp":
        logger.info(
            "config.json declares data_type='mx_fp'; rebuilding as offline AutoRound MXFP%d.",
            qc_kwargs.get("bits", getattr(quant_config, "weight_bits", 0)),
        )
        return build_quant_config(qc_method, **qc_kwargs)

    if (
        "ignored_layers" in qc_kwargs
        and hasattr(quant_config, "ignored_layers")
        and set(qc_kwargs.get("ignored_layers") or []) != set(quant_config.ignored_layers or [])
    ):
        logger.info("config.json ignored_layers differs from active config; rebuilding quant_config.")
        return build_quant_config(qc_method, **qc_kwargs)

    return quant_config
