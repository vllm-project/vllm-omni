# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""StructureContext owns process-wide meta construction patches and their lifetime.

Construction declarations live here until Loader closes the context. Payload
traps remain active after construction patches are removed by seal().
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import wraps
from threading import Lock
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn
from vllm.model_executor.parameter import SharedWeightParameter

from ..errors import ConstructionError, LifecycleError
from ..parameter import copy_parameter_metadata
from .trap import ReadTrap, Violation, reset_after_fork

if TYPE_CHECKING:
    from vllm_omni.diffusion.model_loader.construct import WeightDeclaration

    from .checkpoint import CheckpointMetadata

_LOCK = Lock()
_CURRENT: StructureContext | None = None
logger = logging.getLogger(__name__)


def current_context() -> StructureContext | None:
    """Return the live process-wide context, or None outside its lifetime."""
    return _CURRENT


def swap_meta_parameter(parameter: nn.Parameter, dtype: torch.dtype | None = None) -> None:
    """Make parameter meta with the requested dtype, preserving identity and attrs."""
    if isinstance(parameter, SharedWeightParameter):
        raise ConstructionError(
            "SharedWeightParameter partitions cannot be tracked as a single registered tensor",
            fix="use --weight-backend legacy",
        )
    if parameter.is_meta and (dtype is None or parameter.dtype == dtype):
        return
    tensor = torch.empty_like(parameter, device="meta", dtype=dtype or parameter.dtype)
    parameter_type = type(parameter)
    if parameter_type.__new__ is nn.Parameter.__new__:
        replacement = nn.Parameter.__new__(parameter_type, tensor, requires_grad=parameter.requires_grad)
    else:
        replacement = parameter_type.__new__(parameter_type, tensor)
        replacement.requires_grad_(parameter.requires_grad)
    copy_parameter_metadata(parameter, replacement)
    torch.utils.swap_tensors(parameter, replacement)


class StructureContext:
    """Own one CONSTRUCT/SEALED lifetime; concurrent entry raises LifecycleError."""

    def __init__(self) -> None:
        """Create an inactive context without claiming globals or allocating tensors."""
        self.phase: Literal["CONSTRUCT", "SEALED", "CLOSED"] = "CLOSED"
        self.operation: Literal["construct", "write", "finalize"] = "construct"
        self._entered = False
        self._originals: dict[str, object] = {}
        self.trap = ReadTrap(lambda: self.operation, lambda: self.phase == "CONSTRUCT")
        self.declarations: dict[int, WeightDeclaration] = {}
        self.checkpoint_metadata: list[CheckpointMetadata] = []

    def __enter__(self) -> StructureContext:
        """Claim the singleton and patch construction; reject repeated/live entry."""
        global _CURRENT
        with _LOCK:
            if _CURRENT is not None:
                raise LifecycleError("a structure context is already open, reuse the outer context")
            if self._entered:
                raise LifecycleError("this structure context has already been entered")
            _CURRENT = self
            self._entered = True
            self.phase = "CONSTRUCT"
        try:
            self._install()
            self.trap.install()
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """Restore patches on lexical exit without masking an active exception."""
        try:
            self.close()
        except BaseException:
            if exc is None:
                raise
            logger.exception("structure cleanup failed while preserving the active constructor error")

    def _install(self) -> None:
        """Patch parameter registration and device-only module movement."""
        register = nn.Module.register_parameter
        move = nn.Module.to

        def register_parameter(module: nn.Module, name: str, param: nn.Parameter | None) -> None:
            """Convert valid parameters to meta before ordinary registration."""
            if isinstance(param, nn.Parameter):
                swap_meta_parameter(param)
            register(module, name, param)

        def to(module: nn.Module, *args: object, **kwargs: object) -> nn.Module:
            """Honor PyTorch to overloads, dropping only their device request."""
            _, dtype, non_blocking, memory_format = torch._C._nn._parse_to(*args, **kwargs)
            options = {"non_blocking": non_blocking}
            if dtype is not None:
                options["dtype"] = dtype
            if memory_format is not None:
                options["memory_format"] = memory_format
            return move(module, **options)

        def device_only(module: nn.Module, *args: object, **kwargs: object) -> nn.Module:
            """Keep device-only requests on the structure's current devices."""
            return module

        def to_empty(module: nn.Module, *args: object, **kwargs: object) -> nn.Module:
            """Reject allocation through to_empty during structure construction."""
            raise ConstructionError("Module.to_empty reallocates structure buffers")

        def phase_method(name: str, hook: Callable[..., Any]) -> Callable[..., Any]:
            """Apply construction behavior only during the active construction phase."""
            original = getattr(nn.Module, name)

            @wraps(original)
            def dispatch(*args: Any, **kwargs: Any) -> Any:
                current = current_context()
                if current is not None and current.phase == "CONSTRUCT":
                    return hook(*args, **kwargs)
                return original(*args, **kwargs)

            return dispatch

        replacements: dict[str, Callable[..., Any]] = {
            "register_parameter": register_parameter,
            "to": to,
            "to_empty": to_empty,
        }
        for name in ("cuda", "cpu", "xpu", "npu", "mlu", "musa", "hpu", "ipu", "mtia"):
            if hasattr(nn.Module, name):
                replacements[name] = device_only
        for name, replacement in replacements.items():
            self._originals[name] = vars(nn.Module)[name]
            setattr(nn.Module, name, phase_method(name, replacement))

    def seal(self) -> None:
        """Disable construction patches while retaining read enforcement."""
        if self.phase != "CONSTRUCT":
            raise LifecycleError("only a constructing context can be sealed")
        self._restore()
        self.phase = "SEALED"

    def _restore(self) -> None:
        """Restore the exact original Module attributes, once."""
        for name, original in self._originals.items():
            setattr(nn.Module, name, original)
        self._originals.clear()

    def set_operation(self, operation: Literal["construct", "write", "finalize"]) -> None:
        """Select phase-specific diagnostics; reject operations after close."""
        if self.phase == "CLOSED":
            raise LifecycleError("structure context is closed")
        self.operation = operation

    def close(self) -> tuple[Violation, ...]:
        """Restore globals idempotently and return the most recent blocked reads."""
        global _CURRENT
        try:
            self._restore()
            self.trap.close()
        finally:
            self.declarations.clear()
            self.checkpoint_metadata.clear()
            self.phase = "CLOSED"
            with _LOCK:
                if _CURRENT is self:
                    _CURRENT = None
        return tuple(self.trap.violations)

    def check_violations(self) -> None:
        """Report each retained payload violation using the current operation."""
        self.trap.check_violations()


def _after_fork() -> None:
    """Restore process-local defaults even if a parent thread held a lock."""
    global _LOCK
    _LOCK = Lock()
    reset_after_fork()
    if _CURRENT is not None:
        _CURRENT.close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
