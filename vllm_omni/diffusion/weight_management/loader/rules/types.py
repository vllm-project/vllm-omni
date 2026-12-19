# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Immutable checked-in rules for checkpoint-free HF construction and loading."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from importlib.metadata import PackageNotFoundError, version
from types import MappingProxyType
from typing import Literal

import regex
import torch

from ...errors import ConstructionError
from ..manifest import metadata_digest


@dataclass(frozen=True)
class DtypeRule:
    """Choose the constructor dtype from a caller argument, config, or fixed value."""

    source: Literal["argument", "config", "fixed"] = "argument"
    dtype: torch.dtype | None = None


@dataclass(frozen=True)
class KeepFp32:
    """Select fp32 parameters and the checkpoint rounding semantics."""

    pattern: str
    value: Literal["checkpoint", "stage_rounded"]
    stage_dtypes: tuple[torch.dtype, ...] = ()


@dataclass(frozen=True)
class Conversion:
    """Regex rename/stack or ordered source-pattern merge of checkpoint tensors."""

    kind: Literal["rename", "merge", "stack"]
    dst: str
    src: str = ""
    srcs: tuple[str, ...] = ()
    dim: int = 0


@dataclass(frozen=True)
class WriteTransform:
    """Transform checkpoint values before their single final-storage write."""

    kind: Literal["fold_weight_norm", "transpose", "reshape", "custom"]
    targets: tuple[str, ...]
    on_execution_device: bool = False
    fn: str | None = None
    shape: tuple[int, ...] = ()
    dims: tuple[int, int] = (0, 1)
    sources: tuple[str, ...] = ()
    dim: int = 0


@dataclass(frozen=True)
class Initializer:
    """Initialize an unwritten parameter, optionally from a qualified config function."""

    parameter: str
    kind: Literal["zeros", "ones", "constant", "from_config"] = "zeros"
    value: float = 0.0
    fn: str | None = None


@dataclass(frozen=True)
class RuntimeDtype:
    """Choose a module's execution dtype before its first storage write."""

    module: str
    dtype: torch.dtype
    value: Literal["checkpoint", "stage_rounded"] = "checkpoint"
    platforms: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryFormatRule:
    """Select module paths/types and legacy config/platform layout conditions."""

    module: str = "*"
    format: Literal["contiguous_format", "channels_last", "channels_last_3d"] = "contiguous_format"
    module_type: str | None = None
    config: tuple[tuple[str, str | bool | int], ...] = ()
    platforms: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuleTable:
    """One versioned class contract; validated versions are immutable pinned data."""

    cls: str
    version: int
    validated_with: Mapping[str, str]
    tied: tuple[tuple[str, str], ...] = ()
    ignore_on_load: tuple[str, ...] = ()
    conversions: tuple[Conversion, ...] = ()
    dtype: DtypeRule = DtypeRule()
    keep_fp32: tuple[KeepFp32, ...] = ()
    write_transforms: tuple[WriteTransform, ...] = ()
    initializers: tuple[Initializer, ...] = ()
    runtime_dtype: tuple[RuntimeDtype, ...] = ()
    memory_format: tuple[MemoryFormatRule, ...] = ()
    post_construct: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Freeze nested version data and reject malformed rule boundaries."""
        if not isinstance(self.cls, str) or "." not in self.cls or type(self.version) is not int or self.version < 1:
            raise ConstructionError("rule table requires a qualified class and positive version")
        if any(
            not isinstance(key, str) or not isinstance(value, str) or not value
            for key, value in self.validated_with.items()
        ):
            raise ConstructionError("validated_with requires nonempty pinned library versions")
        object.__setattr__(self, "validated_with", MappingProxyType(dict(self.validated_with)))
        for item in fields(self):
            if isinstance(item.default, tuple) and not isinstance(getattr(self, item.name), tuple):
                raise ConstructionError(f"rule table {item.name} must be immutable tuple data")
        aliases = dict(self.tied)
        if len(aliases) != len(self.tied) or any(
            not alias or not canonical or alias == canonical or canonical in aliases for alias, canonical in self.tied
        ):
            raise ConstructionError("ties must map unique aliases directly to canonical parameters")
        if self.dtype.source not in ("argument", "config", "fixed") or (
            self.dtype.source == "fixed" and not isinstance(self.dtype.dtype, torch.dtype)
        ):
            raise ConstructionError("invalid construction dtype rule")
        rounding: tuple[KeepFp32 | RuntimeDtype, ...] = self.keep_fp32 + self.runtime_dtype
        if any(rule.value not in ("checkpoint", "stage_rounded") for rule in rounding):
            raise ConstructionError("invalid checkpoint rounding rule")
        patterns = list(self.ignore_on_load)
        for conversion in self.conversions:
            patterns.extend(conversion.srcs if conversion.kind == "merge" else (conversion.src,))
        try:
            for pattern in patterns:
                regex.compile(pattern)
        except regex.error as exc:
            raise ConstructionError(f"invalid rule key pattern: {exc}", where=self.cls) from exc
        for conversion in self.conversions:
            if (
                conversion.kind not in ("rename", "merge", "stack")
                or not conversion.dst
                or (not conversion.srcs if conversion.kind == "merge" else not conversion.src)
            ):
                raise ConstructionError("invalid checkpoint conversion")
        for transform in self.write_transforms:
            if (
                transform.kind not in ("fold_weight_norm", "transpose", "reshape", "custom")
                or not transform.targets
                or (transform.kind == "custom" and not transform.fn)
            ):
                raise ConstructionError("invalid final write transform")
        for layout in self.memory_format:
            if layout.format not in ("contiguous_format", "channels_last", "channels_last_3d"):
                raise ConstructionError("invalid rule memory format")
        for runtime in self.runtime_dtype:
            if not isinstance(runtime.dtype, torch.dtype) or not runtime.dtype.is_floating_point:
                raise ConstructionError("runtime dtype must be a floating torch dtype")
        for initializer in self.initializers:
            if (
                not initializer.parameter
                or initializer.kind not in ("zeros", "ones", "constant", "from_config")
                or (initializer.kind == "from_config" and not initializer.fn)
            ):
                raise ConstructionError("invalid parameter initializer")

        def require_immutable(value: object) -> None:
            """Reject mutable containers anywhere inside the frozen rule records."""
            if is_dataclass(value) and not isinstance(value, type):
                for item in fields(value):
                    require_immutable(getattr(value, item.name))
            elif isinstance(value, tuple):
                for item in value:
                    require_immutable(item)
            elif not isinstance(value, (str, int, float, bool, torch.dtype, type(None))):
                raise ConstructionError("rule fields must contain immutable typed data")

        for item in fields(self):
            if item.name != "validated_with":
                require_immutable(getattr(self, item.name))

    @property
    def identity(self) -> str:
        """Include content and version so changed rules cannot reuse host bytes."""
        data = {name: value for name, value in vars(self).items() if name != "validated_with"}
        data["validated_with"] = dict(self.validated_with)

        def encode(value: object) -> object:
            """Canonicalize torch dtypes and frozen records for the content digest."""
            if isinstance(value, torch.dtype):
                return str(value)
            if is_dataclass(value) and not isinstance(value, type):
                return encode(asdict(value))
            if isinstance(value, dict):
                return {key: encode(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return tuple(encode(item) for item in value)
            return value

        return f"{self.cls}:{self.version}:{metadata_digest(encode(data))}"


def validate_versions(table: RuleTable) -> None:
    """Fail closed on unvalidated tables and mismatched installed library versions."""
    library = table.cls.partition(".")[0]
    if library in ("transformers", "diffusers") and library not in table.validated_with:
        raise ConstructionError(f"draft rule table has no validated {library} version", where=table.cls)
    for library, expected in table.validated_with.items():
        try:
            actual = version(library)
        except PackageNotFoundError as exc:
            raise ConstructionError(
                f"rule table requires missing library {library}=={expected}", where=table.cls
            ) from exc
        if actual != expected:
            raise ConstructionError(
                f"rule table requires {library}=={expected}, installed {actual}; revalidate table", where=table.cls
            )
