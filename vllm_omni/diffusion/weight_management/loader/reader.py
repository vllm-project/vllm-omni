# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Header-only native safetensors preflight and bounded, trusted tensor streams.

Sources retain declaration order. Native model writers retain responsibility for
packed names and intentionally ignored keys; ordinary state dictionaries are
checked against their declared destination names before allocation.
"""

from __future__ import annotations

import fnmatch
import inspect
import json
import logging
import math
import mmap
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import chain, groupby, product
from pathlib import Path
from types import FunctionType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

import safetensors
import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightDeclaration, WeightSource

from ..backing import FileStamp
from ..components import ComponentCatalog
from ..errors import LifecycleError, PreflightError
from ..observability import log_event
from .catalog import _canonical, _contains, _join
from .checkpoint import (
    _unique_object,
    detect_format,
    inspect_file,
    load_torch,
    select_torch,
)
from .context import current_context
from .manifest import ExpectedManifest, metadata_digest
from .rules.types import RuleTable
from .transient import resume_materialization

if TYPE_CHECKING:
    from ..interfaces import StartupContext
    from .adapters.types import PreparedAdapters, TensorRef
    from .trap import ReadTrap

logger = logging.getLogger(__name__)
_CACHE_BATCH_BYTES = 1024**3
_RuleObserver = Callable[[str, RuleTable, Mapping[str, torch.Tensor], Mapping[str, torch.Tensor]], None]
_CacheRanges = dict[tuple[str, FileStamp], list[tuple[int, int]]]
_FOR_META: ContextVar[bool] = ContextVar("native_reader_for_meta", default=False)
_VIEW_OPS = frozenset(
    {
        "aten.alias.default",
        "aten.detach.default",
        "aten.slice.Tensor",
        "aten.select.int",
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.t.default",
        "aten.transpose.int",
        "aten.permute.default",
        "aten.split.Tensor",
        "aten.split_with_sizes.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.unsqueeze.default",
        "aten._to_copy.default",
        "aten.clone.default",
    }
)


@dataclass(frozen=True)
class TensorHeader:
    """A selected checkpoint tensor described without reading its payload."""

    key: str
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    data_offset: int | None = None


@dataclass(frozen=True)
class ResolvedFile:
    """Validated file identity plus selected header entries in deterministic order."""

    path: str
    relative: str
    size: int
    stamp: FileStamp
    header_digest: str
    tensors: tuple[TensorHeader, ...]
    revision: str | None = None
    format: Literal["safetensors", "torch"] = "safetensors"
    weights_only: bool = True
    nested_key: str | None = None


@dataclass(frozen=True)
class ResolvedStream:
    """One ordered source stream; binding is the destination module's root path."""

    binding: str
    source: WeightSource | BufferSource
    files: tuple[ResolvedFile, ...]
    pipeline: bool = False
    checkpoint_adapter: object | None = None

    def content_metadata(self) -> dict[str, object]:
        """Exclude local cache paths and timestamps from the shared identity."""
        driver = type(self.checkpoint_adapter)
        qualified = f"{driver.__module__}.{driver.__qualname__}" if self.checkpoint_adapter is not None else None
        return {
            "binding": self.binding,
            "declaration": self.source.content_metadata()
            if isinstance(self.source, WeightSource)
            else asdict(self.source),
            "checkpoint_format": qualified,
            "files": [
                {
                    "relative": file.relative,
                    "size": file.size,
                    "header": file.header_digest,
                    "revision": file.revision,
                    "selected": [(header.key, header.name) for header in file.tensors],
                }
                for file in self.files
            ],
        }


def _serialized_quantization(path: Path) -> bool:
    """Check the source configuration once per checkpoint directory."""
    if not path.is_file():
        return False
    quant = json.loads(path.read_text(encoding="utf-8")).get("quantization_config")
    return isinstance(quant, dict) and any(
        quant.get(key) is True
        for key in ("is_checkpoint_fp8_serialized", "is_checkpoint_nvfp4_serialized", "load_in_8bit", "load_in_4bit")
    )


def _format_namespace(stream: ResolvedStream) -> str:
    """Keep pipeline component format selection separate within the shared binding."""
    return stream.source.add_prefix if stream.pipeline and isinstance(stream.source, WeightSource) else ""


@dataclass(frozen=True)
class Preflight:
    """Public allocation metadata and Loader-owned native reader state."""

    expected_manifest: ExpectedManifest
    content_identities: Mapping[str, str]
    reader_state: NativeReader
    sharded_names: frozenset[str] = frozenset()


def _natural_key(value: str) -> tuple[tuple[int, str | int], ...]:
    """Sort shard suffixes numerically."""
    parts: list[tuple[int, str | int]] = []
    for numeric, chars in groupby(value, str.isdigit):
        part = "".join(chars)
        parts.append((int(numeric), int(part) if numeric else part))
    return tuple(parts)


def _selected(source: WeightSource, key: str) -> bool:
    """Use the same glob policy for tensor keys and nested mappings."""
    return (not source.include or any(fnmatch.fnmatchcase(key, p) for p in source.include)) and not any(
        fnmatch.fnmatchcase(key, p) for p in source.exclude
    )


def _stream_headers(stream: ResolvedStream) -> Iterator[TensorHeader]:
    """Visit selected headers in shard order without opening any payloads."""
    return chain.from_iterable(file.tensors for file in stream.files)


@dataclass(frozen=True)
class _ViewStep:
    """Map output logical indices back through one metadata operation."""

    before: torch.Tensor
    after: torch.Tensor


@dataclass(frozen=True)
class _SlicePlan:
    """Retain view metadata and elementwise conversions, never checkpoint values."""

    meta: torch.Tensor
    layout: torch.Tensor | None
    steps: tuple[_ViewStep, ...] = ()
    dtypes: tuple[torch.dtype, ...] = ()


def _physical_dims(meta: torch.Tensor) -> list[int]:
    """Order dimensions by source-storage traversal, including singleton axes."""
    return sorted(range(meta.ndim), key=lambda dim: meta.stride(dim), reverse=True)


def _address_blocks(shape: tuple[int, ...], stride: tuple[int, ...]) -> list[tuple[int, int]]:
    """Canonicalize the element-address set of a nonoverlapping strided view."""
    blocks: list[tuple[int, int]] = []
    for step, size in sorted((step, size) for size, step in zip(shape, stride) if size > 1):
        if blocks and step == blocks[-1][0] * blocks[-1][1]:
            previous_step, previous_size = blocks.pop()
            blocks.append((previous_step, previous_size * size))
        else:
            blocks.append((step, size))
    return blocks


def _rectangle(layout: torch.Tensor, shape: tuple[int, ...]) -> tuple[slice, ...] | None:
    """Prove a source rectangle covers exactly the affine view's address set."""
    first = layout.storage_offset()
    last = first + sum((size - 1) * step for size, step in zip(layout.shape, layout.stride()))
    source_stride = torch.empty(shape, device="meta").stride()
    selection = []
    lengths = []
    for size, step in zip(shape, source_stride):
        start, stop = first // step % size, last // step % size + 1
        if stop <= start:
            return None
        selection.append(slice(start, stop))
        lengths.append(stop - start)
    if _address_blocks(tuple(lengths), source_stride) != _address_blocks(tuple(layout.shape), layout.stride()):
        return None
    return tuple(selection)


def _contiguous_runs(indices: torch.Tensor) -> Iterator[tuple[int, int]]:
    """Yield slices of sorted indices that can be read as one interval."""
    start = 0
    for stop in (indices.diff() != 1).nonzero().flatten().add(1).tolist():
        yield start, stop
        start = stop
    if start < len(indices):
        yield start, len(indices)


def _source_indices(plan: _SlicePlan, start: int, stop: int) -> torch.Tensor:
    """Invert a bounded logical-output tile without constructing a source mask."""
    indices = torch.arange(start, stop, dtype=torch.int64)
    for step in reversed(plan.steps):
        remaining = indices
        offsets = torch.full_like(indices, step.after.storage_offset() - step.before.storage_offset())
        for size, stride in reversed(tuple(zip(step.after.shape, step.after.stride()))):
            offsets += remaining.remainder(size) * stride
            remaining = torch.div(remaining, size, rounding_mode="floor")
        indices = torch.zeros_like(indices)
        logical_strides = torch.empty(step.before.shape, device="meta").stride()
        for dim in _physical_dims(step.before):
            if step.before.shape[dim] > 1:
                coordinate = torch.div(offsets, step.before.stride(dim), rounding_mode="floor")
                offsets = offsets.remainder(step.before.stride(dim))
                indices += coordinate * logical_strides[dim]
    return indices


def _tiles(plan: _SlicePlan) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Bound the temporary index vector for every non-affine selection."""
    size = plan.meta.numel()
    for start in range(0, size, 65536):
        stop = min(start + 65536, size)
        yield start, stop, _source_indices(plan, start, stop)


def _regular_intervals(plan: _SlicePlan) -> list[tuple[int, int]] | None:
    """Return selected source spans, or None when composition needs the element-index fallback."""
    intervals = [(0, plan.meta.numel())]
    for step in reversed(plan.steps):
        before, after = step.before, step.after
        if (
            before.shape == after.shape
            and before.stride() == after.stride()
            and before.storage_offset() == after.storage_offset()
        ):
            continue
        if not before.is_contiguous():
            return None
        block = 1
        for size, stride in reversed(tuple(zip(after.shape, after.stride()))):
            if size > 1 and stride != block:
                break
            block *= size
        logical_strides = torch.empty(after.shape, device="meta").stride()
        mapped: list[tuple[int, int]] = []
        for start, stop in intervals:
            while start < stop:
                offset = after.storage_offset() - before.storage_offset()
                offset += sum(
                    (start // logical_stride % size) * stride
                    for size, stride, logical_stride in zip(after.shape, after.stride(), logical_strides)
                )
                length = min(stop - start, block - start % block)
                if mapped and mapped[-1][1] == offset:
                    mapped[-1] = (mapped[-1][0], offset + length)
                else:
                    mapped.append((offset, offset + length))
                    if len(mapped) > 4096:
                        return None
                start += length
        intervals = mapped
    return intervals


def _interval_selections(
    start: int, stop: int, shape: tuple[int, ...]
) -> Iterator[tuple[tuple[int | slice, ...], int]]:
    """Decompose one contiguous source interval into maximal aligned rectangles."""
    if not shape:
        if start < stop:
            yield (), 1
        return
    strides = torch.empty(shape, device="meta").stride()
    while start < stop:
        coordinates = [start // stride % size for size, stride in zip(shape, strides)]
        for dim, stride in enumerate(strides):
            if start % stride == 0 and stop - start >= stride:
                count = min(shape[dim] - coordinates[dim], (stop - start) // stride)
                selection = tuple(coordinates[:dim]) + (slice(coordinates[dim], coordinates[dim] + count),)
                selection += (slice(None),) * (len(shape) - dim - 1)
                length = count * stride
                yield selection, length
                start += length
                break


def _convert(value: torch.Tensor, dtypes: tuple[torch.dtype, ...]) -> torch.Tensor:
    """Preserve intermediate dtype rounding on only the selected elements."""
    for dtype in dtypes:
        value = value.to(dtype=dtype)
    return value


class LazyTensor(torch.Tensor):
    """Header-backed tensor whose native view operations defer checkpoint reads.

    Materialized values are not cached, so retaining a stream does not retain a
    component's payload. Meta-target copies consume no payload at all.
    """

    @staticmethod
    def __new__(cls, plan: _SlicePlan, read: Callable[[_SlicePlan], torch.Tensor]) -> LazyTensor:
        """Create a wrapper with the declared metadata and no backing storage."""
        return torch.Tensor._make_wrapper_subclass(
            cls,
            plan.meta.shape,
            strides=plan.meta.stride(),
            storage_offset=plan.meta.storage_offset(),
            dtype=plan.meta.dtype,
            device="cpu",
            requires_grad=False,
        )

    def __init__(self, plan: _SlicePlan, read: Callable[[_SlicePlan], torch.Tensor]) -> None:
        """Retain only a meta view and a Loader-owned materialization callback."""
        self._plan = plan
        self._read = read

    @classmethod
    def __torch_dispatch__(cls, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        """Defer supported view/conversion ops and read before all other operations."""
        kwargs = kwargs or {}
        op = str(func)
        if op in ("aten.cat.default", "aten.stack.default"):
            operands = tuple(args[0])
            dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
            if op == "aten.stack.default":
                operands = tuple(value.unsqueeze(dim) for value in operands)
            return _lazy_cat(operands, dim)
        if op == "aten.as_strided.default":
            raise PreflightError("native lazy tensors do not support storage-based as_strided views")
        meta_copy = op == "aten.copy_.default" and args[0].is_meta
        if (
            meta_copy
            or op in _VIEW_OPS
            and (op != "aten._to_copy.default" or torch.device(kwargs.get("device") or "cpu").type == "cpu")
        ):

            def metadata(value: Any) -> Any:
                return value._plan.meta if isinstance(value, LazyTensor) else value

            meta_args = tree_map(metadata, args)
            if meta_copy:
                func(*meta_args, **kwargs)
                return args[0]
            meta_kwargs = tree_map(metadata, kwargs)
            if op == "aten._to_copy.default":
                meta_kwargs = {**meta_kwargs, "device": torch.device("meta")}
            meta_result = func(*meta_args, **meta_kwargs)
            leaves, spec = tree_flatten(meta_result)
            parent = next(value for value in tree_flatten(args)[0] if isinstance(value, LazyTensor))
            identity = op in {"aten._to_copy.default", "aten.clone.default"}
            layouts: list[torch.Tensor | None] = [None] * len(leaves)
            prior = parent._plan
            parent_layout = prior.layout
            if parent_layout is not None:
                if identity:
                    layouts = [parent_layout]
                else:
                    layout_args = tree_map(
                        lambda value: value._plan.layout if isinstance(value, LazyTensor) else value, args
                    )
                    try:
                        layouts = tree_flatten(func(*layout_args, **meta_kwargs))[0]
                    except RuntimeError:
                        pass
            wrapped = []
            for value, layout in zip(leaves, layouts):
                if not isinstance(value, torch.Tensor):
                    wrapped.append(value)
                    continue
                if (
                    layout is not None
                    and parent_layout is not None
                    and layout.untyped_storage()._cdata != parent_layout.untyped_storage()._cdata
                ):
                    layout = None
                plan = _SlicePlan(
                    value,
                    layout,
                    prior.steps if identity else prior.steps + (_ViewStep(prior.meta, value),),
                    prior.dtypes + ((value.dtype,) if op == "aten._to_copy.default" else ()),
                )
                wrapped.append(LazyTensor(plan, parent._read))
            return tree_unflatten(wrapped, spec)
        real_args, real_kwargs = _materialize((args, kwargs))
        return func(*real_args, **real_kwargs)


def _materialize(value: Any) -> Any:
    """Read each lazy input once for one concrete operation, without retaining it."""
    materialized: dict[int, torch.Tensor] = {}

    def read(item: Any) -> Any:
        """Reuse repeated input references only during this operation."""
        if isinstance(item, LazyTensor):
            if id(item) not in materialized:
                materialized[id(item)] = item._read(item._plan)
            return materialized[id(item)]
        return item

    for_meta = any(
        isinstance(item, torch.Tensor) and item.is_meta or isinstance(item, torch.device) and item.type == "meta"
        for item in tree_flatten(value)[0]
    )
    token = _FOR_META.set(_FOR_META.get() or for_meta)
    try:
        with resume_materialization():
            return tree_map(read, value)
    finally:
        _FOR_META.reset(token)


def _lazy_cat(values: tuple[torch.Tensor, ...], dim: int) -> LazyTensor:
    """Concatenate metadata and read only selected parent runs after downstream views."""
    metas = tuple(value._plan.meta if isinstance(value, LazyTensor) else value.to(device="meta") for value in values)
    meta = torch.cat(metas, dim=dim)
    dim %= meta.ndim
    inner = math.prod(meta.shape[dim + 1 :])
    widths = tuple(value.shape[dim] for value in values)

    def read(plan: _SlicePlan) -> torch.Tensor:
        """Invert one output tile and coalesce exact logical intervals per input."""
        result = torch.empty(plan.meta.numel(), dtype=plan.meta.dtype)
        for start, _, indices in _tiles(plan):
            coordinate = indices.div(inner, rounding_mode="floor").remainder(sum(widths))
            base = 0
            for value, width in zip(values, widths):
                mask = (coordinate >= base) & (coordinate < base + width)
                positions = mask.nonzero().flatten()
                selected = indices[mask]
                source_indices = (
                    selected.div(sum(widths) * inner, rounding_mode="floor") * width * inner
                    + (coordinate[mask] - base) * inner
                    + selected.remainder(inner)
                )
                ordered, permutation = source_indices.sort()
                for begin, end in _contiguous_runs(ordered):
                    first, length = int(ordered[begin]), end - begin
                    if isinstance(value, LazyTensor):
                        flat = value._plan.meta.reshape(-1)
                        region = flat.narrow(0, first, length)
                        selected_plan = _SlicePlan(
                            region,
                            None,
                            value._plan.steps + (_ViewStep(flat, region),),
                            value._plan.dtypes,
                        )
                        part = value._read(selected_plan)
                    else:
                        part = value.reshape(-1).narrow(0, first, length)
                    result[start + positions[permutation[begin:end]]] = _convert(part, plan.dtypes).to(
                        dtype=plan.meta.dtype
                    )
                base += width
        return result.reshape(plan.meta.shape)

    return LazyTensor(_SlicePlan(meta, meta), read)


def lazy_transform(
    operation: Callable[..., torch.Tensor], inputs: tuple[torch.Tensor, ...], device: torch.device | None = None
) -> torch.Tensor:
    """Defer an indivisible final transform so only one target's payload is live."""
    if not any(isinstance(value, LazyTensor) for value in inputs):
        return operation(*(value.to(device) if device is not None else value for value in inputs))
    metas = tuple(value._plan.meta if isinstance(value, LazyTensor) else value.to(device="meta") for value in inputs)
    meta = operation(*metas)

    def read(plan: _SlicePlan) -> torch.Tensor:
        """Transform one target, then select only the consumer's requested output view."""
        values = _materialize(inputs)
        output = operation(*(value.to(device) if device is not None else value for value in values))
        flat = output.reshape(-1)
        result = torch.empty(plan.meta.numel(), dtype=plan.meta.dtype, device=output.device)
        for start, stop, indices in _tiles(plan):
            indices = indices.to(device=output.device)
            result[start:stop] = _convert(flat[indices], plan.dtypes)
        return result.reshape(plan.meta.shape)

    return LazyTensor(_SlicePlan(meta, meta), read)


def _assignment_shape(module: nn.Module, target: torch.Tensor, name: str, tp_size: int) -> tuple[int, ...]:
    """Derive exact source dimensions from existing native linear and shard loaders."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader

    if isinstance(module, LinearBase):
        if name == "weight":
            return module.output_size, module.input_size
        if name == "bias":
            return (module.output_size,)
    shape = list(target.shape)
    loader = getattr(target, "weight_loader", None)
    if isinstance(loader, FunctionType) and loader.__code__ is sharded_weight_loader(0).__code__:
        axis = inspect.getclosurevars(loader).nonlocals["shard_axis"]
        shape[axis] *= tp_size
    return tuple(shape)


def _cast_rule_values(
    values: Mapping[str, torch.Tensor], table: RuleTable, stage: torch.dtype, device_type: str
) -> Iterator[tuple[str, torch.Tensor]]:
    """Apply identical rounding to preflight metadata and transformed writer values."""
    from .rules.execution import value_dtype

    for name, tensor in values.items():
        if tensor.is_floating_point():
            dtype, rounding = value_dtype(table, name, stage, device_type)
            if rounding == "stage_rounded":
                tensor = tensor.to(dtype=stage)
            tensor = tensor.to(dtype=dtype)
        yield name, tensor


class NativeReader:
    """Own resolved native streams and short-lived file handles until Loader close."""

    def __init__(self, ctx: StartupContext, trap: ReadTrap, *, adapters: PreparedAdapters | None = None) -> None:
        """Retain configuration and the existing read trap without opening files."""
        self.ctx = ctx
        self.trap = trap
        self.adapters = adapters
        self.streams: tuple[ResolvedStream, ...] = ()
        self._closed = False
        self.rules: dict[str, tuple[RuleTable, torch.dtype]] = {}
        self.stage_dtypes: dict[str, torch.dtype] = {}
        self.rule_metadata: dict[str, dict[str, torch.Tensor]] = {}
        self._unit_order: dict[str, int] = {}
        self._resolver: Any = None
        self._prefetched: set[tuple[str, str | None, str | None, str | None]] = set()
        self._executor: ThreadPoolExecutor | None = None
        self._synchronous = False
        self._threaded_files: set[str] = set()
        self._read_components: dict[tuple[int, str], str] = {}
        self._quantized_components: frozenset[str] = frozenset()
        self._quantized_roots: tuple[str, ...] = ()
        self._natural_bindings: set[tuple[str, bool]] = set()
        self._reclaimer: ThreadPoolExecutor | None = None
        self._pending_release: Future[None] | None = None
        self._cache_files: _CacheRanges = {}
        self._cache_bytes = 0

    def _threads(
        self, source: WeightSource | BufferSource, binding: str, *, component: str | None = None
    ) -> ThreadPoolExecutor | None:
        """Use configured safetensors workers only for unrestricted ordinary streams."""
        load_config = getattr(self.ctx.vllm_config, "load_config", None)
        prefix = binding or (source.add_prefix.rstrip(".") if isinstance(source, WeightSource) else "")
        quantized = (
            component in self._quantized_components
            if component is not None
            else any(_contains(root, prefix) or _contains(prefix, root) for root in self._quantized_roots)
        )
        if (
            self._synchronous
            or quantized
            or source.format != "safetensors"
            or isinstance(source, WeightSource)
            and (source.include or source.exclude)
            or not getattr(self.ctx.od_config, "enable_multithread_weight_load", False)
            or getattr(load_config, "safetensors_load_strategy", None) == "torchao"
        ):
            return None
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.ctx.od_config.num_weight_load_threads)
        return self._executor

    def _resolution_loader(self, cache_dir: str | None = None) -> Any:
        """Reuse the configured legacy resolver without invoking legacy loading."""
        if self._resolver is None or cache_dir is not None:
            from vllm.config.load import LoadConfig

            from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

            load_config = getattr(self.ctx.vllm_config, "load_config", None) or LoadConfig()
            if cache_dir is not None:
                return DiffusersPipelineLoader(replace(load_config, download_dir=cache_dir), self.ctx.od_config)
            self._resolver = DiffusersPipelineLoader(load_config, self.ctx.od_config)
        return self._resolver

    def _prefetch(self, location: str, folder: str | None, revision: str | None, cache_dir: str | None = None) -> None:
        """Warm the same configured cache/revision that resolution will consume."""
        from vllm_omni.diffusion.model_loader.hub_prefetch import prefetch_subfolders

        key = location, folder, revision, cache_dir
        if key not in self._prefetched:
            config = getattr(self.ctx.vllm_config, "load_config", None)
            prefetch_subfolders(
                location,
                [folder or ""],
                revision=revision,
                cache_dir=cache_dir or getattr(config, "download_dir", None),
                ignore_patterns=getattr(config, "ignore_patterns", None),
            )
            self._prefetched.add(key)

    def _location(self, name: str) -> Path:
        """Resolve existing model-relative locations before Hub classification."""
        location = Path(name)
        model_name = getattr(self.ctx.od_config, "model", None)
        model = Path(model_name) if model_name is not None else None
        relative = model / location if model is not None else location
        if (
            not location.is_absolute()
            and model is not None
            and model.is_dir()
            and (
                relative.exists()
                or name.startswith(".")
                or "/" not in name
                or location.suffix in (".pt", ".pth", ".bin", ".safetensors")
            )
        ):
            location = relative
        return location

    def _files(self, source: WeightSource | BufferSource) -> tuple[Path, tuple[Path, ...]]:
        """Resolve declared formats through the configured project cache/resolver."""
        location = self._location(source.location)
        if location.is_file():
            if isinstance(source, WeightSource) and (source.subfolder or source.files or source.index_file):
                raise PreflightError("file source cannot also select subfolder/files", where=source.location)
            if isinstance(source, BufferSource) and source.file != location.name:
                raise PreflightError("buffer file does not match source location", where=source.location)
            return location.parent, (location,)
        cache_dir = source.cache_dir if isinstance(source, WeightSource) else None
        resolver = self._resolution_loader(cache_dir)
        folder = source.subfolder if isinstance(source, WeightSource) else None
        patterns = source.files if isinstance(source, WeightSource) else (source.file,)
        index_file = source.index_file if isinstance(source, WeightSource) else None
        explicit_files = bool(patterns) and not index_file
        revision = source.revision if isinstance(source, WeightSource) else None
        if revision is None and str(location) == self.ctx.od_config.model:
            revision = self.ctx.od_config.revision
        try:
            if isinstance(source, WeightSource) and source.local_files_only:
                if not location.is_dir():
                    from vllm_omni.transformers_utils.repo_utils import hf_api

                    location = Path(
                        hf_api().snapshot_download(
                            repo_id=source.location,
                            revision=revision,
                            cache_dir=resolver.load_config.download_dir,
                            local_files_only=True,
                        )
                    )
                    if not location.is_dir():
                        raise PreflightError("cached checkpoint directory is missing", where=source.location)
            else:
                self._prefetch(str(location), folder, revision, cache_dir)
            indexed = None
            if not explicit_files:
                from vllm_omni.diffusion.model_loader.diffusers_loader import PT_INDEX_FILES, SAFETENSORS_INDEX_FILES

                indices = (
                    [index_file]
                    if index_file
                    else (
                        SAFETENSORS_INDEX_FILES
                        if source.format == "safetensors"
                        else [*PT_INDEX_FILES, "pytorch_model.bin.index.json"]
                    )
                )
                indexed = resolver._resolve_weight_index(str(location), folder, revision, indices)
                if indexed and any(char in name for name in indexed for char in "*?[]"):
                    raise PreflightError("checkpoint index requires literal shard names", where=source.location)
                patterns = tuple(
                    indexed
                    or patterns
                    or (("*.safetensors",) if source.format == "safetensors" else ("*.bin", "*.pt", "*.pth"))
                )
            paths = []
            for pattern in patterns:
                try:
                    root, matched, _ = resolver._prepare_weights(
                        str(location),
                        folder,
                        revision,
                        source.format == "torch",
                        [pattern],
                    )
                except RuntimeError as exc:
                    if (
                        not explicit_files
                        and indexed is None
                        and source.format == "torch"
                        and "Cannot find any model weights" in str(exc)
                    ):
                        continue
                    raise
                paths.extend(matched)
            if not paths:
                raise PreflightError("source selects no checkpoint files", where=source.location)
            if not explicit_files:
                for index in indices:
                    index_path = Path(root) / index
                    if index_path.is_file():
                        json.loads(index_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            return Path(root), tuple(map(Path, dict.fromkeys(paths)))
        except PreflightError:
            raise
        except Exception as exc:
            raise PreflightError(f"cannot resolve checkpoint source: {exc}", where=source.location) from exc

    def resolve(
        self,
        binding: str,
        source: WeightSource | BufferSource,
        *,
        pipeline: bool = False,
        resolved: tuple[Path, tuple[Path, ...]] | None = None,
    ) -> ResolvedStream:
        """Validate selected files/keys and apply filters before name conversion."""
        root, paths = self._files(source) if resolved is None else resolved
        paths = tuple(sorted(paths, key=lambda path: _natural_key(str(path))))
        if any(".." in path.relative_to(root).parts for path in paths):
            raise PreflightError("checkpoint shard escapes its source directory", where=str(root))
        files = []
        seen: set[str] = set()
        nested_key = source.nested_key if isinstance(source, WeightSource) else None
        inspect = partial(
            inspect_file, format=source.format, weights_only=source.weights_only, nested_key=nested_key, trap=self.trap
        )
        revision = None
        for index, part in enumerate(root.parts[:-1]):
            if part == "snapshots":
                revision = root.parts[index + 1]
        executor = self._threads(source, binding)
        metadata_values = map(inspect, paths) if executor is None else executor.map(inspect, paths)
        for path, metadata in zip(paths, metadata_values):
            if executor is not None:
                self._threaded_files.add(str(path.absolute()))
            context = current_context()
            if context is not None and any(
                item.path == metadata.path and item.stamp != metadata.stamp for item in context.checkpoint_metadata
            ):
                raise PreflightError("checkpoint changed after construction metadata inspection", where=str(path))
            if isinstance(source, WeightSource) and (
                metadata.is_tensor or any(_selected(source, key) for key in metadata.mapping_keys)
            ):
                raise PreflightError(
                    "weight source must select a tensor state mapping; declare nested_key", where=str(path)
                )
            headers = metadata.tensors
            selected = []
            if isinstance(source, BufferSource):
                key = source.key
                if source.format == "torch" and key is None:
                    if not metadata.is_tensor:
                        raise PreflightError("buffer source key=None requires a tensor file", where=str(path))
                    key = ""
                elif not key:
                    key = source.buffer if source.buffer in headers else None
                    if key is None and len(headers) == 1:
                        key = next(iter(headers))
                if key is None or key not in headers:
                    raise PreflightError("buffer source key is missing or ambiguous", where=f"{path}:{source.key}")
                tensor = headers[key]
                selected.append(TensorHeader(key, source.buffer, tensor.shape, tensor.dtype, tensor.data_offset))
            else:
                for key in sorted(headers, key=_natural_key):
                    if not _selected(source, key):
                        continue
                    if source.strip_prefix and not key.startswith(source.strip_prefix):
                        raise PreflightError("selected key lacks strip_prefix", where=f"{path}:{key}")
                    name = source.add_prefix + key[len(source.strip_prefix) :]
                    tensor = headers[key]
                    selected.append(TensorHeader(key, name, tensor.shape, tensor.dtype, tensor.data_offset))
            for header in selected:
                if header.name in seen:
                    raise PreflightError("duplicate selected checkpoint key", where=f"{path}:{header.name}")
                seen.add(header.name)
            files.append(
                ResolvedFile(
                    str(path.absolute()),
                    str(path.relative_to(root)),
                    metadata.stamp.size,
                    metadata.stamp,
                    metadata.digest,
                    tuple(selected),
                    revision,
                    source.format,
                    source.weights_only,
                    nested_key,
                )
            )
        if not seen:
            raise PreflightError("source selects no checkpoint tensors", where=source.location)
        return ResolvedStream(binding, source, tuple(files), pipeline)

    def prepare(
        self,
        model: nn.Module,
        catalog: ComponentCatalog,
        declarations: Mapping[int, WeightDeclaration],
        modules: Mapping[str, nn.Module],
        manifest: ExpectedManifest,
        quantization: Mapping[str, object] | None = None,
        *,
        unit_roots: tuple[tuple[str, ...], ...] = (),
        bounded: bool = False,
        observe_rules: _RuleObserver | None = None,
    ) -> Mapping[str, str]:
        """Resolve headers and identities, raising PreflightError for invalid sources.

        Optional Unit roots order lazy streams after source precedence and rules.
        Roots use pipeline paths; declared stream names remain module-relative.
        """
        self._unit_order = {root: index for index, roots in enumerate(unit_roots) for root in roots}
        self._synchronous = bounded or bool(unit_roots)
        self._quantized_components = frozenset(name for name, value in (quantization or {}).items() if value)
        self._quantized_roots = tuple(
            root for name in self._quantized_components for root in catalog.entries[name].roots
        )
        canonical = _canonical(modules)
        sources_by_name = {
            tensor.name: tensor.source for component in catalog.entries.values() for tensor in component.tensors
        }
        streams = []
        rule_configs: dict[str, dict[str, object]] = {}
        row_shards = {}
        for declaration in declarations.values():
            binding = canonical[id(declaration.module)]
            self.stage_dtypes[binding] = declaration.stage_dtype
            own = [self.resolve(binding, source) for source in declaration.sources]
            own = [
                self._checkpoint_format(
                    stream,
                    declaration.module,
                    SimpleNamespace(prefix=binding + ".", subfolder=getattr(stream.source, "subfolder", None)),
                )
                for stream in own
            ]
            table = None
            if declaration.rules is not None:
                from .rules import resolve_table
                from .rules.execution import configuration

                table = resolve_table(declaration.rules)
                rule_configs[binding] = {
                    "configuration": configuration(declaration.module),
                    "stage_dtype": str(declaration.stage_dtype),
                }
                self.rules[binding] = (table, declaration.stage_dtype)
                self.rule_metadata[binding] = self._rule_values(binding, own, meta=True, observe_rules=observe_rules)
                selected = set(self.rule_metadata[binding])
            elif any(stream.checkpoint_adapter is not None for stream in own):
                selected = set(self._values(binding, own, meta=True))
            else:
                selected = {header.name for stream in own for header in _stream_headers(stream)}
            rule_configs.setdefault(binding, {})["standard_writer"] = declaration.standard
            if declaration.standard:
                unknown = declaration.row_shards.keys() - selected
                if unknown:
                    raise PreflightError("missing declared row shards", where=", ".join(sorted(unknown)))
                for name, shard in declaration.row_shards.items():
                    full_name = _join(binding, name)
                    if sources_by_name.get(full_name) != f"declared:{binding}":
                        raise PreflightError("row shard has no matching declared target", where=full_name)
                    row_shards[full_name] = asdict(shard)
                prefix = binding + "." if binding else ""
                for tensor_entry in manifest.entries:
                    if sources_by_name.get(tensor_entry.name) != f"declared:{binding}":
                        continue
                    if tensor_entry.kind in ("quant_output", "fixed_overlay"):
                        continue
                    relative = tensor_entry.name[len(prefix) :]
                    if (
                        tensor_entry.kind == "buffer"
                        and catalog.entries[tensor_entry.component].hsdp_managed
                        and not declaration.module.get_buffer(relative).is_meta
                    ):
                        continue
                    if table is not None and any(
                        fnmatch.fnmatchcase(relative, rule.parameter) for rule in table.initializers
                    ):
                        continue
                    if not any(
                        name[len(prefix) :] in selected
                        for name in (tensor_entry.name, *tensor_entry.aliases)
                        if name.startswith(prefix)
                    ):
                        raise PreflightError(
                            "required checkpoint key is missing",
                            where=tensor_entry.name,
                            component=tensor_entry.component,
                        )
            streams.extend(own)
        for source in getattr(model, "weights_sources", ()):
            resolver = self._resolution_loader()
            revision = source.revision or (
                self.ctx.od_config.revision if source.model_or_path == self.ctx.od_config.model else None
            )
            location = self._location(source.model_or_path)
            if location.is_file():
                root, paths = str(location.parent), [str(location)]
            else:
                self._prefetch(str(location), source.subfolder, revision)
                root, paths, _ = resolver._prepare_weights(
                    str(location),
                    source.subfolder,
                    revision,
                    getattr(source, "fall_back_to_pt", True),
                    source.allow_patterns_overrides,
                )
            formats = {detect_format(Path(path)) for path in paths}
            if len(formats) != 1:
                raise PreflightError(
                    "pipeline source requires one checkpoint container format", where=source.model_or_path
                )
            format = formats.pop()
            stream = self.resolve(
                "",
                WeightSource(
                    source.model_or_path,
                    files=tuple(source.allow_patterns_overrides or ()),
                    subfolder=source.subfolder,
                    revision=revision,
                    add_prefix=source.prefix,
                    include=source.weight_name_patterns or (),
                    format=format,
                ),
                pipeline=True,
                resolved=(Path(root), tuple(Path(path) for path in paths)),
            )
            streams.append(self._checkpoint_format(stream, model, source))
        self._values("", streams, pipeline=True, meta=True)
        streams = self._adapter_sources(streams, modules)
        if manifest.entries and not streams:
            raise PreflightError("nonempty native catalog has no checkpoint sources")
        self.streams = tuple(streams)
        parallel = self.ctx.od_config.parallel_config
        tp_size = getattr(parallel, "tensor_parallel_size", 1)
        tp_rank = 0
        if tp_size > 1:
            from vllm.distributed import get_tensor_model_parallel_rank

            tp_rank = get_tensor_model_parallel_rank()
        if getattr(parallel, "enable_expert_parallel", False):
            raise PreflightError("native reader does not support expert-parallel checkpoints")
        from .adapters.types import manifest_identity

        for stream in streams:
            for file in stream.files:
                for header in file.tensors:
                    name = _join(stream.binding, header.name)
                    owners = [
                        (len(root), component)
                        for component, entry in catalog.entries.items()
                        for root in entry.roots
                        if _contains(root, name)
                    ]
                    if not owners:
                        continue
                    component = max(owners)[1]
                    self._read_components[id(file), header.key] = component
                    if component in self._quantized_components:
                        self._natural_bindings.add((stream.binding, stream.pipeline))
                    elif self._threads(stream.source, stream.binding, component=component) is not None:
                        self._threaded_files.add(file.path)
        identities = {}
        for component, entry in catalog.entries.items():
            log_event(logger, "meta_materialized", component=component, bytes=0)
            relevant = [
                stream
                for stream in streams
                if (
                    stream.pipeline
                    and any(
                        header.name == root or header.name.startswith(root + ".")
                        for header in _stream_headers(stream)
                        for root in entry.roots
                    )
                )
                or any(tensor.source == f"declared:{stream.binding}" for tensor in entry.tensors)
            ]
            if entry.tensors and not relevant:
                raise PreflightError("component has no native checkpoint stream", component=component)
            component_rule_configs = {
                stream.binding: rule_configs[stream.binding] for stream in relevant if stream.binding in rule_configs
            }
            component_adapters = (
                []
                if self.adapters is None
                else [
                    manifest_identity(adapter)
                    for adapter in self.adapters.manifests
                    if any(
                        item.checkpoint_name == root or item.checkpoint_name.startswith(root + ".")
                        for item in adapter.entries
                        for root in entry.roots
                    )
                ]
            )
            component_rows = {t.name: row_shards[t.name] for t in entry.tensors if t.name in row_shards}
            identities[component] = metadata_digest(
                {
                    "schema": 1,
                    "component": component,
                    "model": self.ctx.od_config.model,
                    "revision": self.ctx.od_config.revision,
                    "roots": entry.roots,
                    "carved": entry.carved,
                    "tensors": manifest.digest(tensor.name for tensor in entry.tensors),
                    "stage_dtype": str(self.ctx.od_config.dtype),
                    "tp": (tp_size, tp_rank),
                    "ep": None,
                    "rules": entry.rule_tables,
                    **({"rule_configs": component_rule_configs} if component_rule_configs else {}),
                    "quantization": None if quantization is None else quantization.get(component),
                    "shard_group": asdict(entry.decl.shard_group) if entry.decl.shard_group is not None else None,
                    "loader_rules_version": 1,
                    **({"row_shards": component_rows} if component_rows else {}),
                    **({"adapters": component_adapters} if component_adapters else {}),
                    "sources": [stream.content_metadata() for stream in relevant],
                }
            )
        return identities

    def _checkpoint_format(self, stream: ResolvedStream, model: nn.Module, source: object) -> ResolvedStream:
        """Use existing per-component quantization dispatch with exact native drivers."""
        if not isinstance(stream.source, WeightSource):
            return stream
        from .checkpoint_formats import adapt_checkpoint

        adapter = self._resolution_loader()._get_checkpoint_adapter(
            model, source, stream.source.format == "safetensors"
        )
        if adapter is None:
            return stream
        adapt_checkpoint(adapter, ())
        return replace(stream, checkpoint_adapter=adapter)

    def iter_tensors(self, binding: str = "", *, pipeline: bool = False) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield lazy values in source order or bounded Unit/key order.

        Bounded ordering spans files and sources using metadata only. Rules keep
        their later-source winners before sorting converted names. Closed readers
        raise LifecycleError.
        """
        if self._closed:
            raise LifecycleError("native reader is closed")
        values = (
            self._rule_values(binding, self.streams)
            if not pipeline and binding in self.rules
            else self._values(binding, self.streams, pipeline=pipeline)
        )
        ordered = self._synchronous or (binding, pipeline) in self._natural_bindings
        order_key = partial(self._order_key, binding)
        names: Iterable[str] = values
        if pipeline and (ordered or (self.adapters is not None and self.adapters.assignments)):
            prefixes = {_format_namespace(stream) for stream in self.streams if stream.pipeline} - {""}
            groups: dict[str, list[str]] = {}
            for name in values:
                namespace = max(
                    (prefix for prefix in prefixes if name.startswith(prefix)),
                    key=len,
                    default=name.partition(".")[0],
                )
                groups.setdefault(namespace, []).append(name)
            names = (name for group in groups.values() for name in sorted(group, key=order_key))
        elif ordered:
            names = sorted(values, key=order_key)
        for name in names:
            if self._closed:
                raise LifecycleError("native reader is closed")
            yield name, values[name]

    def _values(
        self,
        binding: str,
        streams: tuple[ResolvedStream, ...] | list[ResolvedStream],
        *,
        pipeline: bool = False,
        meta: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Choose raw source winners, adapt checkpoint formats, then attach deltas."""
        from .checkpoint_formats import adapt_checkpoint

        selected = [stream for stream in streams if stream.binding == binding and stream.pipeline == pipeline]
        winners = {header.name: index for index, stream in enumerate(selected) for header in _stream_headers(stream)}
        formatted = any(stream.checkpoint_adapter is not None for stream in selected)
        groups: dict[str, list[tuple[int, ResolvedStream]]] = {}
        for index, stream in enumerate(selected):
            namespace = _format_namespace(stream) if formatted else ""
            groups.setdefault(namespace, []).append((index, stream))
        result = {}
        for group in groups.values():
            adapters = {
                type(stream.checkpoint_adapter): stream.checkpoint_adapter
                for _, stream in group
                if stream.checkpoint_adapter is not None
            }
            if len(adapters) > 1:
                raise PreflightError(
                    "mixed checkpoint format drivers in one source namespace are unsupported", where=binding
                )
            values = {
                header.name: self._source_value(file, header, binding=binding, meta=meta, fuse=not adapters)
                for index, stream in group
                for file in stream.files
                for header in file.tensors
                if winners[header.name] == index
            }
            if adapters:
                values = adapt_checkpoint(next(iter(adapters.values())), values.items())
                if not meta:
                    values = {name: self._fuse_formatted(binding, name, value) for name, value in values.items()}
            if len(groups) == 1:
                return values
            result.update(values)
        return result

    def _order_key(self, binding: str, name: str) -> tuple[int, tuple[tuple[int, str | int], ...]]:
        """Assign a prefixed name to its longest dot-delimited Unit root.

        Return Unit position then natural checkpoint-name order, with unmatched
        names after every planned Unit. An empty root matches the whole model.
        """
        path = _join(binding, name)
        while path not in self._unit_order and path:
            path = path.rpartition(".")[0]
        return self._unit_order.get(path, len(self._unit_order)), _natural_key(name)

    def _rule_values(
        self,
        binding: str,
        streams: tuple[ResolvedStream, ...] | list[ResolvedStream],
        *,
        meta: bool = False,
        observe_rules: _RuleObserver | None = None,
    ) -> dict[str, torch.Tensor]:
        """Apply rules to source winners using only meta/lazy values until a final copy."""
        from .rules.execution import convert_keys, transform_values

        table, stage = self.rules[binding]
        inputs = self._values(binding, streams, meta=meta)
        values = convert_keys(table, inputs.items())
        if meta:
            values = transform_values(table, values, torch.device("meta"))
        if meta or not table.write_transforms:
            values.update(_cast_rule_values(values, table, stage, self.ctx.device.type))
        if observe_rules is not None:
            observe_rules(binding, table, inputs, values)
        return values

    def _adapter_headers(self, streams: list[ResolvedStream]) -> dict[str, tuple[ResolvedFile, TensorHeader, bool]]:
        """Index source winners once, then resolve any names produced by format conversion."""
        headers = {}
        groups: dict[tuple[str, bool], list[ResolvedStream]] = {}
        for stream in streams:
            groups.setdefault((stream.binding, stream.pipeline), []).append(stream)
        for (binding, pipeline), group in groups.items():
            prefix = f"{binding}." if binding else ""
            raw = {h.name: (stream, file, h) for stream in group for file in stream.files for h in file.tensors}
            formatted = {_format_namespace(stream) for stream in group if stream.checkpoint_adapter is not None}
            if not formatted:
                for name, (_, file, header) in raw.items():
                    headers[prefix + name] = file, header, False
                continue
            for name, value in self._values(binding, group, pipeline=pipeline, meta=True).items():
                if name in raw:
                    owner, file, _ = raw[name]
                else:
                    owner = max(
                        reversed(group),
                        key=lambda s: len(_format_namespace(s)) if name.startswith(_format_namespace(s)) else -1,
                    )
                    file = owner.files[0]
                header = TensorHeader(name, name, tuple(value.shape), value.dtype)
                headers[prefix + name] = file, header, _format_namespace(owner) in formatted
        return headers

    def _adapter_sources(self, streams: list[ResolvedStream], modules: Mapping[str, nn.Module]) -> list[ResolvedStream]:
        """Validate every target and merge assignment headers before any writing."""
        if self.adapters is None or not self.adapters.manifests:
            return streams
        from .adapters.types import Difference

        headers = self._adapter_headers(streams)
        errors = []
        checked_files = set()
        assignments = {}
        for manifest in self.adapters.manifests:
            for entry in manifest.entries:
                if entry.assignment:
                    assignments[entry.checkpoint_name] = manifest
                for ref in entry.references():
                    file = ref.file
                    if file.path in checked_files:
                        continue
                    checked_files.add(file.path)
                    try:
                        stat = Path(file.path).stat()
                    except OSError as exc:
                        raise PreflightError(f"cannot stat adapter source: {exc}", where=file.path) from exc
                    if FileStamp.from_stat(stat) != file.stamp:
                        errors.append(f"{file.relative}: adapter file changed after header preparation")

        quantized_configs: dict[Path, bool] = {}
        for name, operations in self.adapters.operations.items():
            if name not in headers:
                errors.append(f"{name}: required adapter checkpoint key is missing")
                continue
            file, header, formatted = headers[name]
            config_file = Path(file.path).parent / "config.json"
            if not formatted and config_file not in quantized_configs:
                quantized_configs[config_file] = _serialized_quantization(config_file)
            prefix = name.removesuffix("weight")
            quantized = (
                not header.dtype.is_floating_point
                or header.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
                or any(
                    prefix + suffix in headers for suffix in ("weight_scale", "weight_scale_inv", "qweight", "qzeros")
                )
                or (not formatted and quantized_configs[config_file])
            )
            if quantized:
                errors.append(f"{name}: cannot fuse into an already quantized source")
            for operation in operations:
                if operation.entry.shape != header.shape:
                    errors.append(
                        f"{name}: adapter shape {operation.entry.shape} differs from checkpoint {header.shape}"
                    )
        tensors = {
            _join(path, name): tensor
            for path, module in modules.items()
            for name, tensor in chain(module.named_parameters(recurse=False), module.named_buffers(recurse=False))
        }
        tp = getattr(getattr(self.ctx.od_config, "parallel_config", None), "tensor_parallel_size", 1)
        owners: dict[str, ResolvedStream] = {}
        if self.adapters.assignments:
            for stream in streams:
                if stream.binding:
                    owners.setdefault(stream.binding + ".", stream)
                if stream.pipeline:
                    for header in _stream_headers(stream):
                        owners.setdefault(header.name.partition(".")[0] + ".", stream)
        for entry in self.adapters.assignments:
            name = entry.checkpoint_name
            if name in headers or name in self.adapters.operations:
                errors.append(f"{name}: adapter assignment collides with checkpoint content")
                continue
            target = tensors.get(name)
            if target is None:
                errors.append(f"{name}: assigned adapter key has no destination")
            else:
                module_name, _, parameter_name = name.rpartition(".")
                expected_shape = _assignment_shape(modules[module_name], target, parameter_name, tp)
                if entry.shape != expected_shape:
                    errors.append(f"{name}: assignment shape {entry.shape} differs from source shape {expected_shape}")
            term = entry.terms[0]
            assert isinstance(term, Difference)
            owner = next((stream for prefix, stream in owners.items() if name.startswith(prefix)), None)
            if owner is None:
                errors.append(f"{name}: adapter assignment has no component source")
                continue
            header = replace(term.value.header, name=name[len(owner.binding) + 1 :] if owner.binding else name)
            file = replace(term.value.file, tensors=(header,))
            manifest = assignments[name]
            origin = manifest.location
            source = (
                manifest.extra_sources[0]
                if manifest.extra_sources
                else WeightSource(origin.location, files=(origin.filename,) if origin.filename else ())
            )
            streams.append(ResolvedStream(owner.binding, source, (file,), owner.pipeline))

        if errors:
            raise PreflightError("invalid adapter targets:\n" + "\n".join(errors))
        return streams

    def _source_value(
        self, file: ResolvedFile, header: TensorHeader, *, binding: str = "", meta: bool = False, fuse: bool = True
    ) -> torch.Tensor:
        """Attach pending fusion at the shared source seam, before rules and TP views."""
        name = _join(binding, header.name)
        operations = () if self.adapters is None or not fuse else self.adapters.operations.get(name, ())
        stage = self.stage_dtypes.get(binding, self.ctx.od_config.dtype) if operations else header.dtype
        dtype = (
            stage if any(operation.format.name in ("diffusers", "kohya") for operation in operations) else header.dtype
        )
        tensor = torch.empty(header.shape, device="meta", dtype=dtype)
        if meta:
            return tensor
        read = partial(self._read, file, header)
        if operations:
            read = partial(self._read_source, header, name, stage=stage, read=read)
        return LazyTensor(_SlicePlan(tensor, tensor), read)

    def _fuse_formatted(self, binding: str, name: str, value: torch.Tensor) -> torch.Tensor:
        """Fuse in the format adapter's output coordinates before rule and TP views."""
        full_name = _join(binding, name)
        if self.adapters is None or not self.adapters.operations.get(full_name):
            return value
        if not isinstance(value, LazyTensor):
            raise PreflightError("checkpoint format driver materialized values before writing", where=full_name)
        meta = torch.empty(value.shape, dtype=value.dtype, device="meta")
        header = TensorHeader(name, name, tuple(meta.shape), meta.dtype)

        def source(selected: _SlicePlan) -> torch.Tensor:
            return value._read(
                replace(
                    selected,
                    layout=None,
                    steps=value._plan.steps + selected.steps,
                    dtypes=value._plan.dtypes + selected.dtypes,
                )
            )

        stage = self.stage_dtypes.get(binding, self.ctx.od_config.dtype)
        read = partial(self._read_source, header, full_name, stage=stage, read=source)
        return LazyTensor(_SlicePlan(meta, meta), read)

    def read_adapter(self, reference: TensorRef, device: torch.device) -> torch.Tensor:
        """Materialize one header reference under the existing trusted-reader scope."""
        meta = torch.empty(reference.header.shape, dtype=reference.header.dtype, device="meta")
        return self._read(reference.file, reference.header, _SlicePlan(meta, meta)).to(device=device)

    def _read_source(
        self,
        header: TensorHeader,
        name: str,
        plan: _SlicePlan,
        *,
        stage: torch.dtype,
        read: Callable[[_SlicePlan], torch.Tensor],
    ) -> torch.Tensor:
        """Fuse only consumed views and preserve format rounding before lazy conversions."""
        operations = () if self.adapters is None else self.adapters.operations.get(name, ())
        if self._closed:
            raise LifecycleError("native reader is closed")
        if not operations:
            return read(plan)
        if plan.meta.numel() == 0:
            return torch.empty(plan.meta.shape, dtype=plan.meta.dtype)

        raw = replace(plan, meta=plan.meta.to(dtype=header.dtype), dtypes=())
        weight = read(raw).to(device=self.ctx.device)
        for operation in operations:
            delta = operation.format.delta(operation.entry, self, self.ctx.device)
            if plan.layout is not None:
                selected = delta.as_strided(plan.meta.shape, plan.layout.stride(), plan.layout.storage_offset()).clone(
                    memory_format=torch.contiguous_format
                )
            else:
                selected = torch.empty(plan.meta.numel(), dtype=delta.dtype, device=delta.device)
                for start, stop, indices in _tiles(plan):
                    indices = indices.to(device=delta.device)
                    selected[start:stop] = delta.reshape(-1)[indices]
            del delta
            weight = operation.format.combine(weight, selected.reshape(plan.meta.shape), stage)
            del selected
        return _convert(weight, plan.dtypes)

    def _record_read(self, file: ResolvedFile, header: TensorHeader, layout: torch.Tensor) -> None:
        """Track source storage runs, never the gaps in a sliced or transposed view."""
        if header.data_offset is None or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return
        itemsize = header.dtype.itemsize
        blocks = _address_blocks(tuple(layout.shape), tuple(layout.stride()))
        if not blocks or blocks[0][0] != 1:
            return
        width = blocks[0][1] * itemsize
        if width < mmap.PAGESIZE:
            return
        base = header.data_offset + layout.storage_offset() * itemsize
        ranges = self._cache_files.setdefault((file.path, file.stamp), [])
        for indices in product(*(range(size) for _, size in blocks[1:])):
            start = base + sum(i * step for i, (step, _) in zip(indices, blocks[1:])) * itemsize
            ranges.append((start, start + width))
            self._cache_bytes += width

    @staticmethod
    def _release_cache(files: _CacheRanges) -> None:
        """Reclaim only complete pages covered by this rank's successful reads."""
        page = mmap.PAGESIZE
        for (path, stamp), ranges in files.items():
            try:
                with open(path, "rb", buffering=0) as source:
                    stat = os.fstat(source.fileno())
                    if FileStamp.from_stat(stat) != stamp:
                        continue
                    merged: list[tuple[int, int]] = []
                    for start, end in sorted(ranges):
                        if merged and start <= merged[-1][1]:
                            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                        else:
                            merged.append((start, end))
                    for start, end in merged:
                        start = (start + page - 1) // page * page
                        end = end // page * page
                        if start < end <= stat.st_size:
                            os.posix_fadvise(source.fileno(), start, end - start, os.POSIX_FADV_DONTNEED)
            except OSError:
                logger.debug("Cannot release checkpoint cache for %s", path, exc_info=True)

    def _read(self, file: ResolvedFile, header: TensorHeader, plan: _SlicePlan) -> torch.Tensor:
        """Run eligible selected reads on workers, with per-thread trust and observations."""
        if self._closed:
            raise LifecycleError("native reader is closed")
        if self._cache_bytes >= _CACHE_BATCH_BYTES:
            if self._reclaimer is None:
                self._reclaimer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-reclaim")
            if self._pending_release is not None:
                self._pending_release.result()
            self._pending_release = self._reclaimer.submit(self._release_cache, self._cache_files)
            self._cache_files = {}
            self._cache_bytes = 0
        component = self._read_components.get((id(file), header.key))
        if file.path in self._threaded_files and not self._synchronous and component not in self._quantized_components:
            assert self._executor is not None
            result = self._executor.submit(copy_context().run, self._read_sync, file, header, plan).result()
        else:
            result = self._read_sync(file, header, plan)
        if _FOR_META.get():
            log_event(
                logger,
                "meta_materialized",
                component=component if component is not None else "unknown",
                bytes=result.numel() * result.element_size(),
            )
        return result

    def _read_sync(self, file: ResolvedFile, header: TensorHeader, plan: _SlicePlan) -> torch.Tensor:
        """Read only the view-covered source values before converting selected data."""
        if self._closed:
            raise LifecycleError("native reader is closed")
        try:
            stat = Path(file.path).stat()
            if FileStamp.from_stat(stat) != file.stamp:
                raise PreflightError("checkpoint file changed after preflight", where=file.path)
            if plan.meta.numel() == 0:
                return torch.empty(plan.meta.shape, dtype=plan.meta.dtype)
            with self._payload(file, header) as source, self.trap.trusted():
                layout = plan.layout
                selection = _rectangle(layout, header.shape) if layout is not None else None
                if selection is not None and layout is not None:
                    raw = source[selection]
                    value = _convert(raw, plan.dtypes).contiguous()
                    self._record_read(file, header, raw if file.format == "torch" else layout)
                    order = _physical_dims(layout)
                    value = value.reshape(tuple(plan.meta.shape[dim] for dim in order))
                    return value.permute(tuple(order.index(dim) for dim in range(value.ndim)))
                result = torch.empty(plan.meta.numel(), dtype=plan.meta.dtype)

                def copy_interval(target: torch.Tensor, start: int, stop: int) -> None:
                    cursor = 0
                    for region, length in _interval_selections(start, stop, header.shape):
                        raw = source[region]
                        target[cursor : cursor + length] = _convert(raw, plan.dtypes).reshape(-1)
                        if raw.numel() * header.dtype.itemsize >= mmap.PAGESIZE:
                            view = raw if file.format == "torch" else torch.empty(header.shape, device="meta")[region]
                            self._record_read(file, header, view)
                            del view
                        del raw
                        cursor += length

                intervals = _regular_intervals(plan)
                if intervals is not None:
                    cursor = 0
                    for begin, end in intervals:
                        copy_interval(result[cursor:], begin, end)
                        cursor += end - begin
                else:
                    for start, stop, indices in _tiles(plan):
                        indices, permutation = indices.sort()
                        tile = torch.empty(stop - start, dtype=plan.meta.dtype)
                        for begin, end in _contiguous_runs(indices):
                            copy_interval(tile[begin:end], int(indices[begin]), int(indices[end - 1]) + 1)
                        result[start + permutation] = tile
                return result.reshape(plan.meta.shape)
        except PreflightError:
            raise
        except Exception as exc:
            raise PreflightError(f"cannot read checkpoint tensor: {exc}", where=f"{file.path}:{header.key}") from exc

    @contextmanager
    def _payload(self, file: ResolvedFile, header: TensorHeader) -> Iterator[Any]:
        """Scope mmap owners to one selection so touched pages cannot accumulate."""
        if file.format == "safetensors":
            with safetensors.safe_open(file.path, framework="pt", device="cpu") as handle:
                yield handle.get_slice(header.key)
        else:
            with self.trap.trusted():
                checkpoint = load_torch(Path(file.path))
            value = select_torch(checkpoint, file.nested_key, where=file.path)
            if isinstance(value, torch.Tensor):
                tensor = value
            elif isinstance(value, Mapping):
                tensor = value[header.key]
            else:
                raise PreflightError("invalid checkpoint tensor container", where=file.path)
            if type(tensor) not in (torch.Tensor, nn.Parameter) or tensor.layout != torch.strided:
                raise PreflightError("unsupported checkpoint tensor subclass/layout", where=f"{file.path}:{header.key}")
            yield tensor

    def close(self) -> None:
        """Invalidate lazy callbacks; every materialization already closes its handle."""
        self._closed = True
        self.streams = ()
        self.rules.clear()
        self.stage_dtypes.clear()
        self.rule_metadata.clear()
        self._unit_order.clear()
        self._resolver = None
        self._prefetched.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        if self._reclaimer is not None:
            self._reclaimer.shutdown(wait=True)
            self._reclaimer = None
            self._pending_release = None
        self._release_cache(self._cache_files)
        self._cache_files.clear()
        self._threaded_files.clear()
        self._read_components.clear()
        self._quantized_components = frozenset()
        self._quantized_roots = ()
        self._natural_bindings.clear()
        self.adapters = None
