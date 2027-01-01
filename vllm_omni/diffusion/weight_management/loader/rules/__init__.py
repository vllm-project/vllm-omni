# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checked-in rule registry and Loader producer entry points."""

from types import MappingProxyType

from vllm.utils.import_utils import resolve_obj_by_qualname

from ...errors import ConstructionError
from .qwen3_5 import TABLE as QWEN3_5
from .qwen3_5_text import TABLE as QWEN3_5_TEXT
from .types import (
    Conversion,
    DtypeRule,
    Initializer,
    KeepFp32,
    MemoryFormatRule,
    RuleTable,
    RuntimeDtype,
    WriteTransform,
    validate_versions,
)
from .umt5_encoder import TABLE as UMT5_ENCODER

TABLES = MappingProxyType({table.cls: table for table in (UMT5_ENCODER, QWEN3_5_TEXT, QWEN3_5)})


def resolve_table(reference: RuleTable | str) -> RuleTable:
    """Resolve a qualified table/class name and require its pinned validation versions."""
    table = TABLES.get(reference) if isinstance(reference, str) else reference
    if table is None and isinstance(reference, str):
        try:
            table = resolve_obj_by_qualname(reference)
        except (ImportError, AttributeError, ValueError) as exc:
            raise ConstructionError("cannot resolve qualified rule table", where=reference) from exc
    if not isinstance(table, RuleTable):
        raise ConstructionError("rules must resolve to an immutable RuleTable")
    validate_versions(table)
    return table


__all__ = [
    "TABLES",
    "Conversion",
    "DtypeRule",
    "Initializer",
    "KeepFp32",
    "MemoryFormatRule",
    "RuleTable",
    "RuntimeDtype",
    "WriteTransform",
    "resolve_table",
    "validate_versions",
]
