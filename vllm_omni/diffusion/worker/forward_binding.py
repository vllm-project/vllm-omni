# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from types import FunctionType, MethodType
from typing import TYPE_CHECKING

from torch import nn

if TYPE_CHECKING:
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner


@dataclass(frozen=True, eq=False)
class ForwardPlan:
    """Process-local approval for one revision, never an RPC payload."""

    binding: TransformerForwardBinding
    revision: int
    digest: str


class TransformerForwardBinding:
    """One exclusive writer for an idle, graph-free transformer's Python forward."""

    def __init__(self, runner: DiffusionModelRunner, approved: Mapping[str, FunctionType]) -> None:
        self._runner = runner
        self._pipeline = runner.pipeline
        self._module = self._resolve()
        self._original = inspect.getattr_static(self._module, "forward", None)
        if type(self._original) is not FunctionType or self._original is nn.Module.forward:
            raise ValueError("Expected a plain forward method")
        self._original_code = self._original.__code__
        self._signature = inspect.signature(self._original, follow_wrapped=False)
        self._approved: dict[str, tuple[FunctionType, object]] = {}
        for digest, fn in approved.items():
            if len(digest) != 64 or set(digest) - set("0123456789abcdef") or type(fn) is not FunctionType:
                raise ValueError("Expected a trusted digest-to-function mapping")
            self._approved[digest] = (fn, fn.__code__)
        self._revision = 0
        self._active: MethodType | None = None
        self._undo: tuple[ForwardPlan, MethodType | None] | None = None
        self._check()

    @property
    def revision(self) -> int:
        return self._revision

    def _resolve(self) -> nn.Module:
        pipeline = self._runner.pipeline
        if pipeline is not self._pipeline or not isinstance(pipeline, nn.Module):
            raise RuntimeError("Pipeline missing or replaced")
        if inspect.getattr_static(pipeline, "_denoise_graph_runner", None) is not None or inspect.getattr_static(
            pipeline, "_uses_cudagraph_trees", False
        ):
            raise ValueError("Retained steps require graph-owner rebinding")
        module = pipeline._modules.get("transformer")
        missing = object()
        if module is None or inspect.getattr_static(pipeline, "transformer", missing) is not missing:
            raise ValueError("Expected a registered transformer")
        paths = [path for path, child in pipeline.named_modules(remove_duplicate=False) if child is module]
        if paths != ["transformer"]:
            raise ValueError("Ambiguous transformer aliases")
        if (
            type(pipeline).__getattribute__ is not object.__getattribute__
            or type(pipeline).__getattr__ is not nn.Module.__getattr__
            or type(module).__call__ is not nn.Module.__call__
            or type(module).__getattribute__ is not object.__getattribute__
            or inspect.getattr_static(module, "_call_impl") is not nn.Module._call_impl
            or module._compiled_call_impl is not None
            or "_orig_mod" in module._modules
            or "_hook_registry" in vars(module)
            or "_omni_original_forward" in vars(module)
        ):
            raise ValueError("Wrapped or compiled transformer dispatch is unsupported")
        return module

    def _check(self) -> None:
        if self._resolve() is not self._module:
            raise RuntimeError("Transformer was replaced")
        if inspect.getattr_static(type(self._module), "forward") is not self._original:
            raise RuntimeError("Class forward changed")
        if (
            self._original.__code__ is not self._original_code
            or inspect.signature(self._original, follow_wrapped=False) != self._signature
        ):
            raise RuntimeError("Class forward code or signature changed")
        slot = vars(self._module)
        if ("forward" in slot) != (self._active is not None) or slot.get("forward") is not self._active:
            raise RuntimeError("Instance forward changed")
        self._check_saved(self._active)

    def _check_saved(self, method: MethodType | None) -> None:
        if method is not None and not any(
            method.__func__ is fn
            and fn.__code__ is code
            and inspect.signature(fn, follow_wrapped=False) == self._signature
            for fn, code in self._approved.values()
        ):
            raise RuntimeError("Saved forward changed")

    def _candidate(self, digest: str) -> FunctionType:
        if digest not in self._approved:
            raise ValueError("Unknown candidate digest")
        fn, code = self._approved[digest]
        if (
            fn.__code__ is not code
            or inspect.iscoroutinefunction(fn)
            or inspect.isgeneratorfunction(fn)
            or inspect.isasyncgenfunction(fn)
            or "__signature__" in vars(fn)
            or "__wrapped__" in vars(fn)
        ):
            raise ValueError("Changed or unsupported candidate function")
        if inspect.signature(fn, follow_wrapped=False) != self._signature:
            raise ValueError("Candidate forward signature mismatch")
        return fn

    def preflight(self, target: str, digest: str, *, expected_revision: int) -> ForwardPlan:
        """Validate a trusted, already resolved candidate without calling it."""
        if target != "transformer.forward":
            raise ValueError("Unknown forward target")
        if expected_revision != self._revision:
            raise RuntimeError("Stale binding revision")
        self._check()
        self._candidate(digest)
        return ForwardPlan(self, self._revision, digest)

    def _write(self, value: MethodType | None) -> None:
        if value is None:
            del vars(self._module)["forward"]
        else:
            vars(self._module)["forward"] = value
        self._active = value
        self._revision += 1

    def apply(self, plan: ForwardPlan) -> bool:
        """Install an instance-local method. Return false for an unchanged binding."""
        if plan.binding is not self or plan.revision != self._revision:
            raise RuntimeError("Foreign or stale forward plan")
        self._check()
        fn = self._candidate(plan.digest)
        if fn is (self._original if self._active is None else self._active.__func__):
            return False
        previous = self._active
        self._write(MethodType(fn, self._module))
        self._undo = (plan, previous)
        return True

    def undo(self, plan: ForwardPlan) -> None:
        """Undo the last successful write only if its exact binding is still live."""
        if self._undo is None or self._undo[0] is not plan:
            raise RuntimeError("Not the active forward plan")
        self._check()
        self._check_saved(self._undo[1])
        self._write(self._undo[1])
        self._undo = None

    def restore(self, *, expected_revision: int) -> None:
        """Restore class lookup, distinct from undoing a trial to a previous candidate."""
        if expected_revision != self._revision:
            raise RuntimeError("Stale binding revision")
        self._check()
        if self._active is not None:
            self._write(None)
        self._undo = None
