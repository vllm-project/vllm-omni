# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Resolve diffusion pipeline classes, validate startup contracts, and read capabilities."""

import inspect
from collections.abc import Mapping

from vllm.utils.import_utils import resolve_obj_by_qualname

from vllm_omni.diffusion.data import OmniDiffusionConfig, uses_diffusers_adapter
from vllm_omni.diffusion.registry import DiffusionModelRegistry


class CustomPipelineConfigError(ValueError):
    """Raised when a custom pipeline cannot satisfy the startup contract."""


def _qualified_identity(value: object) -> tuple[str, str]:
    """Return safe class and module labels without rendering arbitrary values."""
    if isinstance(value, str):
        module, separator, name = value.rpartition(".")
        return (name if separator else value, module if separator else "<unknown>")
    if isinstance(value, type):
        return value.__qualname__, getattr(value, "__module__", "<unknown>")
    value_type = type(value)
    return value_type.__qualname__, getattr(value_type, "__module__", "<unknown>")


def _config_error(
    pipeline_ref: object,
    missing_fields: tuple[str, ...],
    *,
    extension_ref: object | None = None,
    error_type: str | None = None,
) -> CustomPipelineConfigError:
    pipeline_name, pipeline_module = _qualified_identity(pipeline_ref)
    details = [
        "Invalid custom diffusion pipeline configuration.",
        f"pipeline_class={pipeline_name!r}",
        f"module={pipeline_module!r}",
        f"missing_fields={', '.join(missing_fields)}",
    ]
    if extension_ref is not None:
        extension_name, extension_module = _qualified_identity(extension_ref)
        details.extend(
            [
                f"worker_extension_class={extension_name!r}",
                f"worker_extension_module={extension_module!r}",
            ]
        )
    if error_type is not None:
        details.append(f"error_type={error_type!r}")
    return CustomPipelineConfigError("; ".join(details))


def _extension_config_error(
    extension_ref: object,
    missing_fields: tuple[str, ...],
    *,
    error_type: str | None = None,
) -> CustomPipelineConfigError:
    extension_name, extension_module = _qualified_identity(extension_ref)
    details = [
        "Invalid custom diffusion worker extension configuration.",
        f"worker_extension_class={extension_name!r}",
        f"worker_extension_module={extension_module!r}",
        f"missing_fields={', '.join(missing_fields)}",
    ]
    if error_type is not None:
        details.append(f"error_type={error_type!r}")
    return CustomPipelineConfigError("; ".join(details))


def _resolve_qualified_object(qualified_name: str, *, worker_extension: bool = False) -> object:
    """Resolve one import path and sanitize every ordinary import exception."""
    try:
        return resolve_obj_by_qualname(qualified_name)
    except Exception as exc:
        error_type = type(exc).__name__
        if worker_extension:
            raise _extension_config_error(qualified_name, ("import",), error_type=error_type) from None
        raise _config_error(qualified_name, ("import",), error_type=error_type) from None


def resolve_custom_pipeline_cls(custom_pipeline_args: Mapping[str, object] | None) -> type | None:
    if not custom_pipeline_args or "pipeline_class" not in custom_pipeline_args:
        return None

    pipeline_cls = custom_pipeline_args["pipeline_class"]

    if isinstance(pipeline_cls, type):
        return pipeline_cls
    if isinstance(pipeline_cls, str):
        resolved = _resolve_qualified_object(pipeline_cls)
        if isinstance(resolved, type):
            return resolved
        raise _config_error(pipeline_cls, ("pipeline_class (class)",))
    raise _config_error(pipeline_cls, ("pipeline_class (qualified name or class)",))


def _constructor_missing_fields(pipeline_cls: type) -> tuple[str, ...]:
    """Find fields that prevent the loader's keyword constructor call."""
    try:
        signature = inspect.signature(pipeline_cls)
    except (TypeError, ValueError):
        return ("constructor.signature",)

    parameters = signature.parameters
    kwargs = {"od_config": object()}
    if "checkpoint_loader" in parameters:
        kwargs["checkpoint_loader"] = object()
    try:
        signature.bind(**kwargs)
    except TypeError:
        missing = [
            name
            for name, parameter in parameters.items()
            if name not in kwargs
            and parameter.default is inspect.Parameter.empty
            and parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        for name in kwargs:
            parameter = parameters.get(name)
            if parameter is not None and parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.VAR_POSITIONAL,
            ):
                missing.append(name)
            elif parameter is None and not any(
                item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()
            ):
                missing.append(name)
        return tuple(f"constructor.{name}" for name in dict.fromkeys(missing or ["arguments"]))
    return ()


def _resolve_worker_extension_cls(extension_ref: str | type) -> type:
    if isinstance(extension_ref, str):
        extension_cls = _resolve_qualified_object(extension_ref, worker_extension=True)
    else:
        extension_cls = extension_ref
    if not isinstance(extension_cls, type):
        raise _extension_config_error(extension_ref, ("worker_extension_class (class)",))
    return extension_cls


def _worker_extension_hook_missing_fields(extension_cls: type) -> tuple[str, ...]:
    """Check that the extension hook accepts an instance, class, or static call."""
    descriptor = inspect.getattr_static(extension_cls, "re_init_pipeline", None)
    hook = getattr(extension_cls, "re_init_pipeline", None)
    if not callable(hook):
        return ("worker_extension.re_init_pipeline",)
    if inspect.iscoroutinefunction(hook) or inspect.isasyncgenfunction(hook):
        return ("worker_extension.re_init_pipeline (synchronous)",)

    try:
        signature = inspect.signature(hook)
    except (TypeError, ValueError):
        return ("worker_extension.re_init_pipeline.signature",)

    custom_args = object()
    call_args: tuple[object, ...]
    if isinstance(descriptor, (staticmethod, classmethod)):
        call_args = (custom_args,)
    elif inspect.isfunction(descriptor):
        call_args = (object(), custom_args)
    else:
        call_args = (custom_args,)
    try:
        signature.bind(*call_args)
    except TypeError:
        return ("worker_extension.re_init_pipeline(custom_pipeline_args)",)
    return ()


def validate_custom_pipeline_config(
    custom_pipeline_args: Mapping[str, object] | None,
    worker_extension_cls: str | type | None = None,
) -> None:
    """Validate custom pipeline startup requirements without constructing it.

    The validator runs only for configurations containing ``pipeline_class``.
    It checks the loader's keyword-constructor contract and, when an explicit
    worker extension is provided, the hook used to install the pipeline.
    """
    if not custom_pipeline_args or "pipeline_class" not in custom_pipeline_args:
        return

    pipeline_ref = custom_pipeline_args["pipeline_class"]
    pipeline_cls = resolve_custom_pipeline_cls(custom_pipeline_args)
    if pipeline_cls is None:
        return

    missing_fields = _constructor_missing_fields(pipeline_cls)
    if missing_fields:
        raise _config_error(pipeline_ref, missing_fields)

    if worker_extension_cls is None:
        return
    extension_cls = _resolve_worker_extension_cls(worker_extension_cls)
    missing_fields = _worker_extension_hook_missing_fields(extension_cls)
    if missing_fields:
        raise _config_error(
            pipeline_ref,
            missing_fields,
            extension_ref=extension_cls,
        )


def resolve_pipeline_cls(od_config: OmniDiffusionConfig) -> type | None:
    """Return the pipeline class the engine will execute, or ``None`` if unknown.

    A custom pipeline wins over the registry; the Diffusers adapter wins over
    the model's native pipeline when ``diffusion_load_format="diffusers"``.
    Capability flags (``supports_*`` class attributes) are read from this class.
    """
    model_cls = resolve_custom_pipeline_cls(getattr(od_config, "custom_pipeline_args", None))
    if model_cls is not None:
        return model_cls
    if uses_diffusers_adapter(od_config):
        return DiffusionModelRegistry._try_load_model_cls("DiffusersAdapterPipeline")
    return DiffusionModelRegistry._try_load_model_cls(getattr(od_config, "model_class_name", None))


def pipeline_supports(od_config: OmniDiffusionConfig, capability: str) -> bool:
    return bool(getattr(resolve_pipeline_cls(od_config), capability, False))


def supports_pre_tokenized_prompt_ids(od_config: OmniDiffusionConfig) -> bool | None:
    """Whether the pipeline honors ``OmniCustomPrompt.prompt_ids`` verbatim.

    In-tree pipelines tokenize text themselves and never read the ids, so a
    request that carries them would silently run unconditioned; they default
    to ``False`` unless the class declares ``supports_pre_tokenized_prompt_ids
    = True``. A user-supplied ``custom_pipeline_args["pipeline_class"]`` is
    outside the engine's knowledge (RL rollouts feed exactly these ids to such
    pipelines), so without a declaration it returns ``None`` and admission
    skips the check; it may still declare ``False`` to opt into rejection.
    """
    flag = "supports_pre_tokenized_prompt_ids"
    custom_cls = resolve_custom_pipeline_cls(getattr(od_config, "custom_pipeline_args", None))
    if custom_cls is not None:
        declared = getattr(custom_cls, flag, None)
        return None if declared is None else bool(declared)
    return pipeline_supports(od_config, flag)
