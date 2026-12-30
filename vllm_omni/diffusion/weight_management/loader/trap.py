# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ReadTrap rejects checkpoint payloads outside thread-local trusted readers.

It patches public readers, imported aliases, and late imports. A reversible
ledger restores exact descriptors and retains violations after caught errors.
"""

from __future__ import annotations

import inspect
import sys
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from threading import RLock, get_ident, local
from types import MethodType, ModuleType
from typing import Any

import safetensors
import safetensors.torch
import torch
from torch import nn

from ..errors import ConstructionError, FinalizeError, LifecycleError, WeightManagementError, WriteError

_ACTIVE: ReadTrap | None = None
_PATCH_LOCK = RLock()
_ABSENT = object()
_ReaderMap = dict[int, tuple[Callable[..., Any], Callable[..., Any]]]
_IN_FLIGHT: set[_ImportLoader] = set()
_CLASSES = (
    ("transformers.modeling_utils", "PreTrainedModel", "from_pretrained"),
    ("transformers.models.auto.auto_factory", "_BaseAutoModelClass", "from_pretrained"),
    ("diffusers.models.modeling_utils", "ModelMixin", "from_pretrained"),
    ("diffusers.pipelines.pipeline_utils", "DiffusionPipeline", "from_pretrained"),
    ("diffusers.loaders.single_file_model", "FromOriginalModelMixin", "from_single_file"),
)


def call_location() -> str:
    """Return the first caller outside framework and weight management code."""
    frame = inspect.currentframe()
    try:
        while frame is not None:
            name = frame.f_globals.get("__name__", "")
            if name.partition(".")[0] not in (
                "torch",
                "safetensors",
                "transformers",
                "diffusers",
            ) and not name.startswith(("vllm_omni.diffusion.weight_management", "vllm_omni.diffusion.model_loader")):
                return f"{frame.f_code.co_filename}:{frame.f_lineno}/{frame.f_code.co_name}"
            frame = frame.f_back
    finally:
        del frame
    return "<unknown>"


@dataclass(frozen=True)
class Violation:
    """Rejected operation kind, public call name, and external caller location."""

    kind: str
    call: str
    where: str
    thread_id: int
    blocked: bool = True


@dataclass(frozen=True)
class _Patch:
    """An attribute can be restored only while its installed binding is still present."""

    owner: object
    original: object
    installed: object


def _unwrap_reader(readers: _ReaderMap, value: object) -> object:
    """Unwrap only functions and bound methods belonging to the given guard."""
    func = value.__func__ if type(value) is MethodType else value
    pair = readers.get(id(func))
    if pair is None or func is not pair[1]:
        return value
    return MethodType(pair[0], value.__self__) if type(value) is MethodType else pair[0]


def _has_real_tensor(value: object) -> bool:
    """Recognize real tensors in state-dictionary values and extra-state containers."""
    if isinstance(value, torch.Tensor):
        return not value.is_meta
    if isinstance(value, Mapping):
        return any(_has_real_tensor(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_has_real_tensor(item) for item in value)
    return False


class ReadTrap:
    """Own reversible reader patches; operation selects phase-specific errors."""

    def __init__(self, operation: Callable[[], str], constructing: Callable[[], bool]) -> None:
        """Create an inactive trap; callbacks report current operation and construction phase."""
        self._operation = operation
        self._constructing = constructing
        self._local = local()
        self._patches: dict[tuple[int, str], _Patch] = {}
        self._functions: _ReaderMap = {}
        self.violations: deque[Violation] = deque(maxlen=64)
        self._finder = _ImportFinder()

    def _patch(self, owner: object, name: str, replacement: object, *, restore: object = _ABSENT) -> None:
        """Keep the restore target paired with the wrapper still installed on this attribute."""
        key = (id(owner), name)
        current = vars(owner).get(name, _ABSENT)
        previous = self._patches.get(key)
        if previous is not None and current is previous.installed:
            return
        original = current if restore is _ABSENT else restore
        self._patches[key] = _Patch(owner, original, replacement)
        if current is not replacement:
            setattr(owner, name, replacement)

    def _guard(self, original: Callable[..., Any], name: str) -> Callable[..., Any]:
        """Share one wrapper across the reader, its aliases and inherited methods."""
        if pair := self._functions.get(id(original)):
            return pair[1]

        @wraps(original)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            trap = _ACTIVE
            if name.endswith(".safe_open"):
                return _SafeHandle(original(*args, **kwargs))
            if trap is None:
                return original(*args, **kwargs)
            if name == "Module.load_state_dict":
                if trap._constructing() and _has_real_tensor(args[1] if len(args) > 1 else kwargs.get("state_dict")):
                    trap.check("state_dict", name)
            else:
                trap.check("payload", name)
            return original(*args, **kwargs)

        self._functions[id(original)] = self._functions[id(guarded)] = original, guarded
        return guarded

    def install(self) -> None:
        """Patch readers and aliases once; restore all owned changes if installation fails."""
        global _ACTIVE
        with _PATCH_LOCK:
            if _ACTIVE is self:
                return
            if _ACTIVE is not None:
                raise LifecycleError("another checkpoint read trap is active")
            _ACTIVE = self
        try:
            for owner, name in (
                (safetensors, "safe_open"),
                (safetensors.torch, "safe_open"),
                (safetensors.torch, "load_file"),
                (safetensors.torch, "load"),
                (torch, "load"),
                (torch.serialization, "load"),
                (nn.Module, "load_state_dict"),
            ):
                self._patch(owner, name, self._guard(getattr(owner, name), f"{owner.__name__}.{name}"))
            self._patch_classes()
            for module in tuple(sys.modules.values()):
                if isinstance(module, ModuleType):
                    self._scan_aliases(module)
            sys.meta_path.insert(0, self._finder)
        except BaseException:
            self.close()
            raise

    def _patch_classes(self, imported: ModuleType | None = None) -> None:
        """Patch loaded factories without imports, restricting late scans to the new module's classes."""
        for module_name, class_name, method_name in _CLASSES:
            module = sys.modules.get(module_name)
            root = vars(module).get(class_name) if module is not None else None
            if root is None or not issubclass(type(root), type):
                continue
            candidates = [root]
            if imported is not None:
                candidates.extend(
                    value
                    for value in tuple(vars(imported).values())
                    if issubclass(type(value), type) and issubclass(value, root)
                )
            seen: set[type] = set()
            while candidates:
                cls = candidates.pop()
                if cls in seen:
                    continue
                seen.add(cls)
                if imported is None:
                    candidates.extend(type.__subclasses__(cls))
                if cls is not root and method_name not in vars(cls):
                    continue
                previous = self._patches.get((id(cls), method_name))
                if previous is not None and vars(cls).get(method_name) is previous.installed:
                    continue
                descriptor = inspect.getattr_static(cls, method_name, None)
                if isinstance(descriptor, classmethod):
                    guarded = self._guard(descriptor.__func__, f"{cls.__name__}.{method_name}")
                    self._patch(cls, method_name, classmethod(guarded))

    def _scan_aliases(self, module: ModuleType) -> None:
        """Guard concrete reader aliases and record original bindings without resolving lazy globals."""
        if module.__name__.partition(".")[0] in ("torch", "safetensors"):
            return
        for name, value in tuple(vars(module).items()):
            match = self._functions.get(id(value))
            if match is not None and (value is match[0] or value is match[1]):
                self._patch(module, name, match[1], restore=match[0])
            elif type(value) is MethodType and id(value.__func__) in self._functions:
                original, guarded = self._functions[id(value.__func__)]
                restore = value if value.__func__ is original else MethodType(original, value.__self__)
                self._patch(module, name, MethodType(guarded, value.__self__), restore=restore)

    def check(self, kind: str, call: str) -> None:
        """Record and reject an untrusted call before it can consume tensor bytes."""
        if _ACTIVE is self and not getattr(self._local, "depth", 0):
            violation = Violation(kind, call, call_location(), get_ident())
            self.violations.append(violation)
            raise self._error_type()(
                f"checkpoint read rejected: {call}",
                where=violation.where,
                fix="use --weight-backend legacy or declare a structure-only component",
            )

    def _error_type(self) -> type[WeightManagementError]:
        """Choose diagnostics by operation independently of CONSTRUCT/SEALED state."""
        return {"construct": ConstructionError, "write": WriteError, "finalize": FinalizeError}[self._operation()]

    def check_violations(self) -> None:
        """Raise with every retained violation, including exceptions caught by models."""
        if self.violations:
            details = "\n".join(f"{item.call} at {item.where}" for item in tuple(self.violations))
            raise self._error_type()(f"checkpoint read violations:\n{details}", fix="use --weight-backend legacy")

    @contextmanager
    def trusted(self) -> Iterator[None]:
        """Allow nested reader calls on this thread only; unwind trust on exceptions."""
        self._local.depth = getattr(self._local, "depth", 0) + 1
        try:
            yield
        finally:
            self._local.depth -= 1

    def close(self) -> None:
        """Restore every patch; retain failed restores for retry without masking active errors."""
        global _ACTIVE
        with _PATCH_LOCK:
            if _ACTIVE is self:
                _ACTIVE = None
            self._restore()

    def _restore(self) -> None:
        """Restore bindings and retain retired wrappers for imports spanning multiple startups."""
        if self._finder in sys.meta_path:
            sys.meta_path.remove(self._finder)
        active_error = sys.exc_info()[0] is not None
        error: BaseException | None = None
        for key in reversed(tuple(self._patches)):
            patch = self._patches[key]
            name = key[1]
            try:
                current = vars(patch.owner).get(name, _ABSENT)
                original = patch.original if current is patch.installed else _unwrap_reader(self._functions, current)
                if original is _ABSENT and current is not _ABSENT:
                    delattr(patch.owner, name)
                elif original is not current:
                    setattr(patch.owner, name, original)
            except BaseException as exc:
                if error is None:
                    error = exc
            else:
                del self._patches[key]
        for loader in _IN_FLIGHT:
            loader.retired.update(self._functions)
        if not self._patches:
            self._functions.clear()
        if error is not None and not active_error:
            raise error


def reset_after_fork() -> None:
    """Drop a possibly orphaned parent lock before restoring inherited readers."""
    global _PATCH_LOCK
    _PATCH_LOCK = RLock()
    _IN_FLIGHT.clear()
    if _ACTIVE is not None:
        _ACTIVE.close()


class _SafeHandle:
    """Proxy safetensors headers without exposing unchecked payload operations."""

    def __init__(self, handle: Any) -> None:
        """Retain the opaque upstream safe_open handle without retaining a startup context."""
        self._handle = handle

    def __enter__(self) -> _SafeHandle:
        """Enter the original handle but return the guarded proxy."""
        self._handle.__enter__()
        return self

    def __exit__(self, *args: Any) -> Any:
        """Close the underlying file with the upstream context-manager arguments."""
        return self._handle.__exit__(*args)

    def __getattr__(self, name: str) -> Any:
        """Expose active header methods, or delegate all attributes after close."""
        if _ACTIVE is None or name in ("keys", "metadata", "offset_keys"):
            return getattr(self._handle, name)
        raise AttributeError(name)

    def get_tensor(self, name: str) -> torch.Tensor:
        """Read one tensor only under current-thread trust."""
        if (trap := _ACTIVE) is not None:
            trap.check("payload", "safe_open.get_tensor")
        return self._handle.get_tensor(name)

    def get_tensors(self) -> dict[str, torch.Tensor]:
        """Guard the upstream bulk tensor API as well as individual reads."""
        if (trap := _ACTIVE) is not None:
            trap.check("payload", "safe_open.get_tensors")
        return self._handle.get_tensors()

    def get_slice(self, name: str) -> _SafeSlice:
        """Return guarded slice metadata without materializing tensor bytes."""
        return _SafeSlice(self._handle.get_slice(name))


class _SafeSlice:
    """Allow slice shape/dtype metadata and guard every materializing subscript."""

    def __init__(self, value: Any) -> None:
        """Keep the opaque safetensors slice without retaining a startup context."""
        self._value = value

    def get_shape(self) -> list[int]:
        """Return dimensions from the safetensors header."""
        return self._value.get_shape()

    def get_dtype(self) -> str:
        """Return dtype from the safetensors header."""
        return self._value.get_dtype()

    def __getitem__(self, index: Any) -> torch.Tensor:
        """Materialize the upstream tensor slice only within trusted scope."""
        if (trap := _ACTIVE) is not None:
            trap.check("payload", "safe_open.get_slice.__getitem__")
        return self._value[index]


class _ImportLoader:
    """Delegate import execution then let ReadTrap patch the completed namespace."""

    def __init__(self, loader: Any) -> None:
        """Retain the upstream import loader without changing its other protocols."""
        self._loader = loader
        self.retired: _ReaderMap = {}

    def __getattr__(self, name: str) -> Any:
        """Preserve optional loader operations such as package resource access."""
        return getattr(self._loader, name)

    def create_module(self, spec: Any) -> ModuleType | None:
        """Delegate custom module creation, or request ordinary Python creation."""
        method = getattr(self._loader, "create_module", None)
        if method is None:
            return None
        module = None
        with _PATCH_LOCK:
            _IN_FLIGHT.add(self)
        try:
            module = method(spec)
            return module
        finally:
            self._finish(module, spec)

    def exec_module(self, module: ModuleType) -> None:
        """Track loader restoration, execute upstream code, and guard completed globals."""
        if module.__loader__ is self:
            module.__loader__ = self._loader
        with _PATCH_LOCK:
            _IN_FLIGHT.add(self)
        try:
            self._loader.exec_module(module)
        finally:
            self._finish(module)

    def _finish(self, module: ModuleType | None, spec: Any = None) -> None:
        """Reconcile a module after either loader callback, even if its spec was restored."""
        with _PATCH_LOCK:
            _IN_FLIGHT.discard(self)
            if spec is not None and _ACTIVE is not None and spec.loader is self._loader:
                _ACTIVE._patch(spec, "loader", self)
            if module is None:
                self.retired.clear()
                return
            if self.retired:
                self._restore_aliases(module)
            if _ACTIVE is not None:
                _ACTIVE._patch_classes(module)
                _ACTIVE._scan_aliases(module)

    def _restore_aliases(self, module: ModuleType) -> None:
        """Undo only retired wrappers, preserving bindings installed by a newer trap."""
        for name, value in tuple(vars(module).items()):
            original = _unwrap_reader(self.retired, value)
            if original is not value:
                setattr(module, name, original)
        self.retired.clear()


class _ImportFinder:
    """Wrap existing finders without recursively invoking the active meta path."""

    def __init__(self) -> None:
        """Track nested finder calls on the importing thread."""
        self._local = local()

    def find_spec(self, fullname: str, path: Any = None, target: ModuleType | None = None) -> Any:
        """Delegate once per finder/thread, allowing nested imports without recursion."""
        finding = getattr(self._local, "finding", None)
        if finding is None:
            finding = self._local.finding = set()
        for finder in tuple(sys.meta_path):
            if finder is self or id(finder) in finding:
                continue
            finding.add(id(finder))
            try:
                spec = finder.find_spec(fullname, path, target)
            finally:
                finding.remove(id(finder))
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    with _PATCH_LOCK:
                        if _ACTIVE is not None and not isinstance(spec.loader, _ImportLoader):
                            _ACTIVE._patch(spec, "loader", _ImportLoader(spec.loader))
                return spec
        return None
