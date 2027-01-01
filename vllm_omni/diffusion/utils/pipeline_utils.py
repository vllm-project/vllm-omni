# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Resolve diffusion pipeline classes, validate startup contracts, and read capabilities."""

import inspect
from collections.abc import Mapping
from functools import partial, partialmethod

import torch.nn as nn
from vllm.utils.import_utils import resolve_obj_by_qualname

from vllm_omni.diffusion.data import OmniDiffusionConfig, uses_diffusers_adapter
from vllm_omni.diffusion.registry import DiffusionModelRegistry


class CustomPipelineConfigError(ValueError):
    """Raised when a custom pipeline cannot satisfy the startup contract."""


def _qualified_identity(value: object) -> tuple[str, str]:
    """Return safe class and module labels without rendering arbitrary values.

    Args:
        value: A qualified name, class, or other configuration value.

    Returns:
        A pair containing a class label and module label.
    """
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
    include_pipeline: bool = True,
) -> CustomPipelineConfigError:
    """Build an error using safe identity labels and contract fields.

    Args:
        pipeline_ref: The configured pipeline reference or extension reference.
        missing_fields: Constructor, import, or hook fields that failed checks.
        extension_ref: An extension reference to include when available.
        error_type: The ordinary exception class name, without its message.
        include_pipeline: Whether to include pipeline identity fields.

    Returns:
        A sanitized custom pipeline configuration error.
    """
    if include_pipeline:
        pipeline_name, pipeline_module = _qualified_identity(pipeline_ref)
        details = [
            "Invalid custom diffusion pipeline configuration.",
            f"pipeline_class={pipeline_name!r}",
            f"module={pipeline_module!r}",
        ]
    else:
        details = ["Invalid custom diffusion worker extension configuration."]
    if extension_ref is not None:
        extension_name, extension_module = _qualified_identity(extension_ref)
        details.extend(
            [
                f"worker_extension_class={extension_name!r}",
                f"worker_extension_module={extension_module!r}",
            ]
        )
    details.append(f"missing_fields={', '.join(missing_fields)}")
    if error_type is not None:
        details.append(f"error_type={error_type!r}")
    return CustomPipelineConfigError("; ".join(details))


def _resolve_qualified_object(qualified_name: str, *, worker_extension: bool = False) -> object:
    """Resolve one class reference and sanitize ordinary import exceptions.

    Args:
        qualified_name: The configured module and object name.
        worker_extension: Whether the reference identifies an extension.

    Returns:
        The object resolved from the qualified name.

    Raises:
        CustomPipelineConfigError: The import failed; the cause text is suppressed.
    """
    try:
        return resolve_obj_by_qualname(qualified_name)
    except Exception as exc:
        error_type = type(exc).__name__
        if worker_extension:
            raise _config_error(
                qualified_name,
                ("import",),
                extension_ref=qualified_name,
                error_type=error_type,
                include_pipeline=False,
            ) from None
        raise _config_error(qualified_name, ("import",), error_type=error_type) from None


def resolve_custom_pipeline_cls(custom_pipeline_args: Mapping[str, object] | None) -> type | None:
    """Resolve the optional custom pipeline reference in loader arguments.

    Args:
        custom_pipeline_args: Pipeline loader arguments, if configured.

    Returns:
        The resolved class, or ``None`` when no custom pipeline was selected.

    Raises:
        CustomPipelineConfigError: The value cannot resolve to a class.
    """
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


def _bound_method(owner: type, name: str) -> object:
    """Bind standard method descriptors to a placeholder without constructing the owner."""
    descriptor = inspect.getattr_static(owner, name, None)
    if inspect.isfunction(descriptor) or isinstance(descriptor, (staticmethod, classmethod, partialmethod)):
        return descriptor.__get__(object(), owner)
    return getattr(owner, name, None)


def _constructor_missing_fields(pipeline_cls: type) -> tuple[str, ...]:
    """Find fields that prevent the loader's keyword constructor call.

    Args:
        pipeline_cls: The resolved pipeline class.

    Returns:
        Constructor field labels for a failed bind, or an empty tuple.
    """
    try:
        signature = inspect.signature(pipeline_cls)
    except (TypeError, ValueError):
        return ("constructor.signature",)

    kwargs = {"od_config": object()}
    if "checkpoint_loader" in signature.parameters:
        kwargs["checkpoint_loader"] = object()

    missing = _bind_constructor(signature, kwargs)
    if missing or not issubclass(pipeline_cls, nn.Module):
        return missing
    if inspect.getattr_static(pipeline_cls, "__init__") is not nn.Module.__init__:
        return ()
    if getattr(pipeline_cls, "call_super_init", False) is False:
        return ("constructor.od_config",)

    mro = pipeline_cls.__mro__
    owner = next(base for base in mro[mro.index(nn.Module) + 1 :] if "__init__" in vars(base))
    if owner is object:
        return ("constructor.od_config",)
    forwarded_init = _bound_method(owner, "__init__")
    if not callable(forwarded_init):
        return ("constructor.signature",)
    try:
        forwarded_signature = inspect.signature(forwarded_init)
    except (TypeError, ValueError):
        return ("constructor.signature",)
    return _bind_constructor(forwarded_signature, kwargs)


def _bind_constructor(signature: inspect.Signature, kwargs: dict[str, object]) -> tuple[str, ...]:
    """Return only the field names that prevent binding the loader's actual keywords."""
    parameters = signature.parameters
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
    """Resolve and type-check a worker extension class reference.

    Args:
        extension_ref: A qualified class name or already imported class.

    Returns:
        The resolved extension class.

    Raises:
        CustomPipelineConfigError: The reference fails to resolve to a class.
    """
    if isinstance(extension_ref, str):
        extension_cls = _resolve_qualified_object(extension_ref, worker_extension=True)
    else:
        extension_cls = extension_ref
    if not isinstance(extension_cls, type):
        raise _config_error(
            extension_ref,
            ("worker_extension_class (class)",),
            extension_ref=extension_ref,
            include_pipeline=False,
        )
    return extension_cls


def _is_deferred_hook(hook: object) -> bool:
    """Recognize coroutine and generator functions, including wrapped callable instances."""
    if isinstance(hook, (partial, partialmethod)):
        hook = hook.func
    return any(
        inspect.iscoroutinefunction(target) or inspect.isasyncgenfunction(target) or inspect.isgeneratorfunction(target)
        for target in (hook, getattr(hook, "__call__", None))
    )


def _worker_extension_hook_missing_fields(extension_cls: type) -> tuple[str, ...]:
    """Check that the hook accepts the synchronous call made by the wrapper.

    Args:
        extension_cls: The resolved worker extension class.

    Returns:
        A field label when the bound hook is missing, deferred, or cannot bind.
    """
    hook = _bound_method(extension_cls, "re_init_pipeline")
    if not callable(hook):
        return ("worker_extension.re_init_pipeline",)
    descriptor = inspect.getattr_static(extension_cls, "re_init_pipeline", None)
    if _is_deferred_hook(hook) or (isinstance(descriptor, partialmethod) and _is_deferred_hook(descriptor)):
        return ("worker_extension.re_init_pipeline (synchronous)",)

    try:
        signature = inspect.signature(hook)
    except (TypeError, ValueError):
        return ("worker_extension.re_init_pipeline.signature",)

    try:
        signature.bind(object())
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
    if custom_pipeline_args is None:
        return
    pipeline_cls = resolve_custom_pipeline_cls(custom_pipeline_args)
    if pipeline_cls is None:
        return

    pipeline_ref = custom_pipeline_args["pipeline_class"]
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
