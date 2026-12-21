# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dim-0 byte-range striped safetensors loader with staggered multi-rank scheduling."""

from __future__ import annotations

import contextlib
import json
import math
import mmap
import os
import queue
import re
import struct
import sys
import threading
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

SliceKind = Literal["full", "dim0", "dim0_halves", "grouped_qkv_dim0"]

DEFAULT_NUM_WORKERS = 16
DEFAULT_STRIPE_BYTES = 8 * 1024 * 1024
DEFAULT_STRIPE_THRESHOLD = 16 * 1024 * 1024
DEFAULT_MAX_TE_LAYERS = 50
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000

_SMALL_CAP = 16 * 1024 * 1024
_STD_CAP = 264 * 1024 * 1024
_JUMBO_POOL_LIMIT = 512 * 1024 * 1024

_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {}
for _st_name, _torch_attr in (
    ("BOOL", "bool"),
    ("U8", "uint8"),
    ("I8", "int8"),
    ("I16", "int16"),
    ("U16", "uint16"),
    ("F16", "float16"),
    ("BF16", "bfloat16"),
    ("I32", "int32"),
    ("U32", "uint32"),
    ("F32", "float32"),
    ("I64", "int64"),
    ("U64", "uint64"),
    ("F64", "float64"),
    ("C64", "complex64"),
    ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E4M3FNUZ", "float8_e4m3fnuz"),
    ("F8_E5M2", "float8_e5m2"),
    ("F8_E5M2FNUZ", "float8_e5m2fnuz"),
):
    _dt = getattr(torch, _torch_attr, None)
    if _dt is not None:
        _DTYPE_MAP[_st_name] = (_dt, _dt.itemsize)

_TE_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
_TE_DIM0_SUFFIXES = (
    "embed_tokens.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
)
_DIT_DIM0_SUFFIXES = (
    ".adaln_proj.linear.weight",
    ".adaln_proj.linear.bias",
)
_DIT_DIM0_EXACT = frozenset(
    {
        "video_patch_proj.weight",
        "video_patch_proj.bias",
        "audio_patch_proj.weight",
        "audio_patch_proj.bias",
        "condition_proj.weight",
        "condition_proj.bias",
        "time_embedder.proj_in.weight",
        "time_embedder.proj_in.bias",
        "final_layer.video_out.weight",
        "final_layer.video_out.bias",
        "final_layer.audio_out.weight",
        "final_layer.audio_out.bias",
    }
)


@dataclass(frozen=True)
class TensorReadPlan:
    name: str
    shard_path: str
    dtype: torch.dtype
    full_shape: tuple[int, ...]
    slice_shape: tuple[int, ...]
    ranges: tuple[tuple[int, int], ...]
    kind: SliceKind
    tp_rank: int
    tp_size: int

    @property
    def nbytes(self) -> int:
        return sum(length for _, length in self.ranges)


@dataclass(frozen=True)
class ReadPlanStats:
    total_disk_bytes: int
    skipped_bytes: int
    read_bytes: int
    num_tensors: int
    num_skipped: int
    num_sliced: int
    num_shards_total: int
    num_shards_read: int

    @property
    def saved_bytes(self) -> int:
        return self.total_disk_bytes - self.read_bytes

    @property
    def reduction_ratio(self) -> float:
        if self.total_disk_bytes <= 0:
            return 0.0
        return self.saved_bytes / self.total_disk_bytes


def _natural_sort_key(path: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", os.path.basename(path))]


def _pread_exact(fd: int, buf: memoryview, offset: int, chunk_bytes: int) -> None:
    total = len(buf)
    done = 0
    preadv = getattr(os, "preadv", None)
    while done < total:
        end = total if (total - done) <= chunk_bytes else (done + chunk_bytes)
        if preadv is not None:
            view = buf if (done == 0 and end == total) else buf[done:end]
            try:
                n = preadv(fd, (view,), offset + done)
            finally:
                if view is not buf:
                    view.release()
            if n <= 0:
                raise OSError(f"Short read on fd={fd} at offset={offset + done}: got {done}/{total} bytes")
            done += n
        else:
            chunk = os.pread(fd, end - done, offset + done)
            if not chunk:
                raise OSError(f"Short read on fd={fd} at offset={offset + done}: got {done}/{total} bytes")
            n = len(chunk)
            buf[done : done + n] = chunk
            done += n


def _validate_header_tensors(header: dict[str, Any], data_size: int, path: str | Path) -> None:
    spans: list[tuple[int, int, str]] = []
    for name, meta in header.items():
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid tensor entry {name!r} in {path}")
        dtype_str = meta.get("dtype")
        dtype_info = _DTYPE_MAP.get(dtype_str) if isinstance(dtype_str, str) else None
        if dtype_info is None:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name!r} in {path}")
        _, elem_size = dtype_info

        shape = meta.get("shape")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for {name!r} in {path}")

        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or type(offsets[0]) is not int
            or type(offsets[1]) is not int
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for {name!r} in {path}")

        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise ValueError(
                f"Out-of-bounds data_offsets {(start, end)} for {name!r} in {path} (data_size={data_size})"
            )
        expected_bytes = math.prod(shape) * elem_size
        if end - start != expected_bytes:
            raise ValueError(
                f"Byte length mismatch for {name!r} in {path}: offsets span {end - start}, "
                f"shape {shape} with {dtype_str} expects {expected_bytes}"
            )
        spans.append((start, end, name))

    spans.sort()
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            raise ValueError(f"Non-contiguous or overlapping data_offsets for {name!r} in {path}")
        cursor = end
    if cursor != data_size:
        raise ValueError(f"Incomplete safetensors payload in {path}: covered {cursor}/{data_size} bytes")


def parse_safetensors_header(path: str | Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """Read and validate the safetensors header and tensor byte ranges via ``os.pread``."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        file_size = os.fstat(fd).st_size
        if file_size < 8:
            raise ValueError(f"Safetensors file too small ({file_size} bytes): {path}")

        len_buf = bytearray(8)
        with memoryview(len_buf) as len_mv:
            _pread_exact(fd, len_mv, 0, 8)
        header_len = struct.unpack("<Q", len_buf)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Invalid safetensors header size {header_len} in {path} (max {MAX_SAFETENSORS_HEADER_BYTES})"
            )
        if header_len > file_size - 8:
            raise ValueError(f"Safetensors header size {header_len} exceeds file size {file_size} in {path}")

        header_buf = bytearray(header_len)
        with memoryview(header_buf) as header_mv:
            _pread_exact(fd, header_mv, 8, DEFAULT_STRIPE_BYTES)
    finally:
        os.close(fd)

    try:
        header = json.loads(header_buf.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {path}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path}")

    metadata = header.pop("__metadata__", None)
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError(f"Safetensors __metadata__ must be a JSON object in {path}")

    data_base = 8 + header_len
    _validate_header_tensors(header, file_size - data_base, path)
    return data_base, header


def should_skip_text_encoder_weight(name: str, max_layers: int = DEFAULT_MAX_TE_LAYERS) -> bool:
    if name in ("lm_head.weight", "model.language_model.norm.weight"):
        return True
    match = _TE_LAYER_RE.match(name)
    return match is not None and int(match.group(1)) >= max_layers


def order_shards_for_rank(
    shard_paths: Sequence[str | Path],
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> list[str]:
    """Stagger shard traversal across TP ranks (opposite ends for TP=2, cyclic rotation for TP>2)."""
    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"Invalid tp_rank={tp_rank} for tp_size={tp_size}")
    ordered = sorted((str(path) for path in shard_paths), key=_natural_sort_key)
    n = len(ordered)
    if tp_size <= 1 or n <= 1:
        return ordered
    if tp_size == 2:
        return list(reversed(ordered)) if tp_rank == 1 else ordered
    start = (tp_rank * n) // tp_size
    return ordered[start:] + ordered[:start]


def _classify_default_slice(name: str, component: str) -> SliceKind:
    if component == "text_encoder":
        if name.startswith("model.language_model.") and name.endswith(_TE_DIM0_SUFFIXES):
            return "dim0"
        return "full"
    if component == "transformer":
        if name.endswith(".attn.qkv_proj.weight"):
            return "grouped_qkv_dim0"
        if name.endswith(".mlp.fc1.weight"):
            return "dim0_halves"
        if name in _DIT_DIM0_EXACT or name.endswith(_DIT_DIM0_SUFFIXES):
            return "dim0"
        return "full"
    return "full"


def build_read_plan(
    shard_paths: Sequence[str | Path],
    *,
    component: str,
    tp_rank: int = 0,
    tp_size: int = 1,
    max_te_layers: int = DEFAULT_MAX_TE_LAYERS,
    skip_names: Collection[str] | None = None,
    dim0_names: Collection[str] | None = None,
    dim0_halves_names: Collection[str] | None = None,
    grouped_qkv_names: Collection[str] | None = None,
) -> tuple[list[TensorReadPlan], ReadPlanStats]:
    """Build a TP byte-range read plan sorted by staggered shard order and ascending file offset."""
    ordered_shards = order_shards_for_rank(shard_paths, tp_rank=tp_rank, tp_size=tp_size)
    shard_order = {shard: idx for idx, shard in enumerate(ordered_shards)}
    explicit_targets = dim0_names is not None or dim0_halves_names is not None or grouped_qkv_names is not None
    dim0_set = frozenset(dim0_names) if dim0_names is not None else frozenset()
    halves_set = frozenset(dim0_halves_names) if dim0_halves_names is not None else frozenset()
    qkv_set = frozenset(grouped_qkv_names) if grouped_qkv_names is not None else frozenset()
    skip_set = frozenset(skip_names) if skip_names is not None else frozenset()

    plans: list[TensorReadPlan] = []
    shards_read: set[str] = set()
    total_disk_bytes = 0
    skipped_bytes = 0
    read_bytes = 0
    num_skipped = 0
    num_sliced = 0

    for shard in ordered_shards:
        data_base, header = parse_safetensors_header(shard)
        for name, meta in header.items():
            off0, off1 = meta["data_offsets"]
            nbytes_full = off1 - off0
            total_disk_bytes += nbytes_full

            if name in skip_set or (
                component == "text_encoder" and should_skip_text_encoder_weight(name, max_te_layers)
            ):
                skipped_bytes += nbytes_full
                num_skipped += 1
                continue

            dtype, elem_size = _DTYPE_MAP[meta["dtype"]]
            shape = tuple(meta["shape"])
            abs_off = data_base + off0
            if nbytes_full == 0:
                plans.append(TensorReadPlan(name, shard, dtype, shape, shape, (), "full", tp_rank, tp_size))
                shards_read.add(shard)
                continue

            kind: SliceKind = "full"
            if tp_size > 1 and shape:
                if explicit_targets:
                    if name in qkv_set:
                        kind = "grouped_qkv_dim0"
                    elif name in halves_set:
                        kind = "dim0_halves"
                    elif name in dim0_set:
                        kind = "dim0"
                else:
                    kind = _classify_default_slice(name, component)

            row_bytes = math.prod(shape[1:]) * elem_size
            if kind in ("dim0", "grouped_qkv_dim0") and shape[0] % tp_size == 0:
                rows_local = shape[0] // tp_size
                r0 = tp_rank * rows_local
                n_read = rows_local * row_bytes
                plans.append(
                    TensorReadPlan(
                        name=name,
                        shard_path=shard,
                        dtype=dtype,
                        full_shape=shape,
                        slice_shape=(rows_local, *shape[1:]),
                        ranges=((abs_off + r0 * row_bytes, n_read),),
                        kind=kind,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                    )
                )
                read_bytes += n_read
                num_sliced += 1
            elif kind == "dim0_halves" and shape[0] % (2 * tp_size) == 0:
                half_rows = shape[0] // 2
                part_rows = half_rows // tp_size
                r_gate = tp_rank * part_rows
                r_up = half_rows + tp_rank * part_rows
                n_part = part_rows * row_bytes
                plans.append(
                    TensorReadPlan(
                        name=name,
                        shard_path=shard,
                        dtype=dtype,
                        full_shape=shape,
                        slice_shape=(2 * part_rows, *shape[1:]),
                        ranges=(
                            (abs_off + r_gate * row_bytes, n_part),
                            (abs_off + r_up * row_bytes, n_part),
                        ),
                        kind="dim0_halves",
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                    )
                )
                read_bytes += 2 * n_part
                num_sliced += 1
            else:
                plans.append(
                    TensorReadPlan(
                        name=name,
                        shard_path=shard,
                        dtype=dtype,
                        full_shape=shape,
                        slice_shape=shape,
                        ranges=((abs_off, nbytes_full),),
                        kind="full",
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                    )
                )
                read_bytes += nbytes_full
            shards_read.add(shard)

    plans.sort(key=lambda p: (shard_order[p.shard_path], p.ranges[0][0] if p.ranges else 0))

    stats = ReadPlanStats(
        total_disk_bytes=total_disk_bytes,
        skipped_bytes=skipped_bytes,
        read_bytes=read_bytes,
        num_tensors=len(plans),
        num_skipped=num_skipped,
        num_sliced=num_sliced,
        num_shards_total=len(ordered_shards),
        num_shards_read=len(shards_read),
    )
    return plans, stats


def discover_dit_dim0_targets(
    transformer: nn.Module,
) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    """Return ``(dim0_names, dim0_halves_names, grouped_qkv_names, skip_names)`` for an unquantized DiT."""
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        UnquantizedLinearMethod,
    )

    from .adaln_cache import projection_names

    dim0_names: set[str] = set()
    dim0_halves_names: set[str] = set()
    grouped_qkv_names: set[str] = set()

    for mod_name, mod in transformer.named_modules():
        if not isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod):
            continue
        tp_size = int(getattr(mod, "tp_size", 1))
        tp_rank = int(getattr(mod, "tp_rank", 0))
        if tp_size <= 1 or not (0 <= tp_rank < tp_size):
            continue
        weight = getattr(mod, "weight", None)
        if (
            not isinstance(weight, nn.Parameter)
            or getattr(weight, "output_dim", None) != 0
            or getattr(weight, "is_sharded_weight", False)
            or getattr(weight, "packed_dim", None) is not None
        ):
            continue

        raw_w = f"{mod_name}.weight" if mod_name else "weight"
        mod_cls = type(mod)
        if mod_cls is ColumnParallelLinear:
            dim0_names.add(raw_w)
            bias = getattr(mod, "bias", None)
            if (
                isinstance(bias, nn.Parameter)
                and getattr(bias, "output_dim", None) == 0
                and not getattr(bias, "is_sharded_weight", False)
                and getattr(bias, "packed_dim", None) is None
            ):
                dim0_names.add(f"{mod_name}.bias" if mod_name else "bias")
        elif mod_cls is MergedColumnParallelLinear and raw_w.endswith(".mlp.fc1.weight"):
            output_sizes = getattr(mod, "output_sizes", None)
            if (
                isinstance(output_sizes, (list, tuple))
                and len(output_sizes) == 2
                and output_sizes[0] == output_sizes[1]
                and output_sizes[0] % tp_size == 0
                and int(weight.shape[0]) == (2 * int(output_sizes[0])) // tp_size
            ):
                dim0_halves_names.add(raw_w)
        elif mod_cls is QKVParallelLinear and raw_w.endswith(".attn.qkv_proj.weight"):
            total_h = int(getattr(mod, "total_num_heads", 0))
            total_kvh = int(getattr(mod, "total_num_kv_heads", 0))
            head_dim = int(getattr(mod, "head_size", 0))
            v_head_dim = int(getattr(mod, "v_head_size", 0))
            kv_replicas = int(getattr(mod, "num_kv_head_replicas", 1))
            if (
                total_h > 0
                and total_h == total_kvh
                and head_dim > 0
                and head_dim == v_head_dim
                and kv_replicas == 1
                and total_h % tp_size == 0
                and int(weight.shape[0]) == 3 * (total_h // tp_size) * head_dim
            ):
                grouped_qkv_names.add(raw_w)

    adaln_cache = getattr(transformer, "adaln_cache", None)
    skip_names = (
        projection_names(transformer.arch.num_layers)
        if adaln_cache is not None and getattr(adaln_cache, "online_checkpoint", False)
        else frozenset()
    )
    return (
        frozenset(dim0_names),
        frozenset(dim0_halves_names),
        frozenset(grouped_qkv_names),
        frozenset(skip_names),
    )


def discover_text_encoder_dim0_targets(text_encoder: nn.Module) -> frozenset[str]:
    """Return unquantized dim-0 TP-sharded checkpoint keys for a Qwen3-VL encoder."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from .encoder import (
        MiniMaxH3Qwen3VLMergedColumnParallelLinear,
        MiniMaxH3Qwen3VLQKVParallelLinear,
        MiniMaxH3Qwen3VLVocabParallelEmbedding,
    )

    if not getattr(text_encoder, "is_loaded", False) or getattr(text_encoder, "quant_config", None) is not None:
        return frozenset()
    if int(getattr(text_encoder, "_tp_size", 1)) <= 1:
        return frozenset()

    dim0_names: set[str] = set()
    text_model = getattr(text_encoder, "text_model", None)
    if text_model is None:
        return frozenset()
    if isinstance(getattr(text_model, "embed_tokens", None), MiniMaxH3Qwen3VLVocabParallelEmbedding):
        dim0_names.add("model.language_model.embed_tokens.weight")

    for idx, layer in enumerate(getattr(text_model, "layers", ())):
        qkv = getattr(getattr(layer, "self_attn", None), "qkv_proj", None)
        if isinstance(qkv, MiniMaxH3Qwen3VLQKVParallelLinear) and isinstance(
            getattr(qkv, "quant_method", None), UnquantizedLinearMethod
        ):
            for proj in ("q_proj", "k_proj", "v_proj"):
                dim0_names.add(f"model.language_model.layers.{idx}.self_attn.{proj}.weight")
        gate_up = getattr(getattr(layer, "mlp", None), "gate_up_proj", None)
        if isinstance(gate_up, MiniMaxH3Qwen3VLMergedColumnParallelLinear) and isinstance(
            getattr(gate_up, "quant_method", None), UnquantizedLinearMethod
        ):
            for proj in ("gate_proj", "up_proj"):
                dim0_names.add(f"model.language_model.layers.{idx}.mlp.{proj}.weight")
    return frozenset(dim0_names)


def _alloc_anon_mmap(nbytes: int) -> mmap.mmap:
    return mmap.mmap(-1, max(int(nbytes), mmap.PAGESIZE))


def _close_mmap_if_idle(mm: mmap.mmap) -> bool:
    if mm.closed:
        return False
    if sys.getrefcount(mm) == 3:
        with contextlib.suppress(BufferError):
            mm.close()
            return True
    return False


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    fn = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fn is not None and flag is not None:
        with contextlib.suppress(OSError):
            fn(fd, offset, length, flag)


def _pool_get(pool: queue.Queue[mmap.mmap], stop_event: threading.Event) -> mmap.mmap | None:
    while not stop_event.is_set():
        try:
            return pool.get(timeout=0.05)
        except queue.Empty:
            continue
    return None


def _drain_queue(q: queue.Queue[Any]) -> list[Any]:
    items: list[Any] = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


@dataclass
class _TensorJob:
    spec: TensorReadPlan
    fd: int
    buf: mmap.mmap
    target_pool: queue.Queue[mmap.mmap] | None
    slot_bytes: int
    mv: memoryview
    total_bytes: int
    remaining: int
    lock: threading.Lock = field(default_factory=threading.Lock)
    error: BaseException | None = None


def iter_striped_safetensors(
    plan: Sequence[TensorReadPlan],
    *,
    num_workers: int = DEFAULT_NUM_WORKERS,
    stripe_bytes: int = DEFAULT_STRIPE_BYTES,
    stripe_threshold: int = DEFAULT_STRIPE_THRESHOLD,
    max_inflight: int = 4,
    drop_page_cache: bool = False,
) -> Iterator[tuple[TensorReadPlan, torch.Tensor]]:
    """Stream planned safetensors slices via striped concurrent ``os.preadv``."""
    if not plan:
        return

    workers = max(1, int(num_workers))
    stripe_sz = max(4096, int(stripe_bytes))
    threshold = max(stripe_sz, int(stripe_threshold))

    pools: list[queue.Queue[mmap.mmap]] = []

    def _make_pool(count: int, slot_bytes: int) -> tuple[queue.Queue[mmap.mmap], int]:
        q: queue.Queue[mmap.mmap] = queue.Queue()
        for _ in range(count):
            q.put(_alloc_anon_mmap(slot_bytes))
        pools.append(q)
        return q, slot_bytes

    small_specs = [s for s in plan if 0 < s.nbytes <= _SMALL_CAP]
    std_specs = [s for s in plan if _SMALL_CAP < s.nbytes <= _STD_CAP]
    jumbo_specs = [s for s in plan if _STD_CAP < s.nbytes <= _JUMBO_POOL_LIMIT]

    small_pool = (
        _make_pool(min(len(small_specs), max(2, min(workers, 16))), max(s.nbytes for s in small_specs))
        if small_specs
        else None
    )
    std_pool = (
        _make_pool(min(len(std_specs), max(2, min(max_inflight, 3))), max(s.nbytes for s in std_specs))
        if std_specs
        else None
    )
    jumbo_pool = _make_pool(min(len(jumbo_specs), 2), max(s.nbytes for s in jumbo_specs)) if jumbo_specs else None

    out_q: queue.Queue[Any] = queue.Queue()
    sentinel = object()
    stop_event = threading.Event()
    io_sem = threading.Semaphore(workers)
    io_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-striped-io")

    fd_lock = threading.Lock()
    open_fds: dict[str, int] = {}
    shard_remaining: dict[str, int] = {}
    for s in plan:
        shard_remaining[s.shard_path] = shard_remaining.get(s.shard_path, 0) + 1

    task_cond = threading.Condition()
    inflight_tasks = 0

    def get_fd(path: str) -> int:
        with fd_lock:
            fd = open_fds.get(path)
            if fd is None:
                fd = os.open(path, os.O_RDONLY)
                open_fds[path] = fd
            return fd

    def release_shard(path: str) -> None:
        with fd_lock:
            rem = shard_remaining[path] - 1
            shard_remaining[path] = rem
            if rem == 0:
                fd = open_fds.pop(path, None)
                if fd is not None:
                    if drop_page_cache:
                        _fadvise_dontneed(fd, 0, 0)
                    os.close(fd)

    def _acquire_buf(spec: TensorReadPlan) -> tuple[mmap.mmap, queue.Queue[mmap.mmap] | None, int] | None:
        nbytes = spec.nbytes
        if nbytes > _JUMBO_POOL_LIMIT:
            return _alloc_anon_mmap(nbytes), None, nbytes
        if nbytes > _STD_CAP:
            pool_entry = jumbo_pool
        elif nbytes > _SMALL_CAP:
            pool_entry = std_pool
        else:
            pool_entry = small_pool
        assert pool_entry is not None
        pool_q, cap = pool_entry
        buf = _pool_get(pool_q, stop_event)
        return None if buf is None else (buf, pool_q, cap)

    def _return_or_close(buf: mmap.mmap, pool_q: queue.Queue[mmap.mmap] | None) -> None:
        if pool_q is not None:
            pool_q.put(buf)
        else:
            _close_mmap_if_idle(buf)

    def _finalize_job(job: _TensorJob) -> None:
        with contextlib.suppress(Exception):
            job.mv.release()
        if job.error is not None or stop_event.is_set():
            _return_or_close(job.buf, job.target_pool)
            release_shard(job.spec.shard_path)
            if job.error is not None:
                stop_event.set()
                out_q.put(job.error)
            return
        if drop_page_cache:
            for off, length in job.spec.ranges:
                if length >= 64 * 1024 * 1024:
                    _fadvise_dontneed(job.fd, off, length)
        out_q.put((job.spec, job.buf, job.total_bytes, job.target_pool, job.slot_bytes))
        release_shard(job.spec.shard_path)

    def _run_stripe(job: _TensorJob, buf_pos: int, file_off: int, seg_len: int) -> None:
        nonlocal inflight_tasks
        should_finalize = False
        try:
            if not stop_event.is_set():
                sub = job.mv[buf_pos : buf_pos + seg_len]
                try:
                    _pread_exact(job.fd, sub, file_off, chunk_bytes=stripe_sz)
                except BaseException as exc:
                    with job.lock:
                        if job.error is None:
                            job.error = exc
                    stop_event.set()
                finally:
                    sub.release()
            with job.lock:
                job.remaining -= 1
                should_finalize = job.remaining == 0
        finally:
            io_sem.release()
            try:
                if should_finalize:
                    _finalize_job(job)
            finally:
                with task_cond:
                    inflight_tasks -= 1
                    if inflight_tasks == 0:
                        task_cond.notify_all()

    def _build_stripes(spec: TensorReadPlan) -> tuple[list[tuple[int, int, int]], int]:
        tasks: list[tuple[int, int, int]] = []
        pos = 0
        do_stripe = workers > 1 and spec.nbytes >= threshold
        for off, length in spec.ranges:
            if length == 0:
                continue
            if do_stripe and length > stripe_sz:
                for delta in range(0, length, stripe_sz):
                    tasks.append((pos + delta, off + delta, min(stripe_sz, length - delta)))
            else:
                tasks.append((pos, off, length))
            pos += length
        return tasks, pos

    def coordinator() -> None:
        nonlocal inflight_tasks
        try:
            for spec in plan:
                if stop_event.is_set():
                    break
                if spec.nbytes == 0:
                    out_q.put((spec, None, 0, None, 0))
                    release_shard(spec.shard_path)
                    continue
                acquired_buf = _acquire_buf(spec)
                if acquired_buf is None:
                    break
                buf, target_pool, slot_bytes = acquired_buf
                try:
                    fd = get_fd(spec.shard_path)
                    mv = memoryview(buf)
                except BaseException as exc:
                    _return_or_close(buf, target_pool)
                    release_shard(spec.shard_path)
                    stop_event.set()
                    out_q.put(exc)
                    break

                tasks, total_bytes = _build_stripes(spec)
                job = _TensorJob(spec, fd, buf, target_pool, slot_bytes, mv, total_bytes, remaining=len(tasks))
                submitted = 0
                for buf_pos, file_off, seg_len in tasks:
                    got_slot = False
                    while not stop_event.is_set():
                        if io_sem.acquire(timeout=0.05):
                            got_slot = True
                            break
                    if not got_slot or stop_event.is_set():
                        if got_slot:
                            io_sem.release()
                        break
                    with task_cond:
                        inflight_tasks += 1
                    try:
                        io_pool.submit(_run_stripe, job, buf_pos, file_off, seg_len)
                        submitted += 1
                    except BaseException as exc:
                        io_sem.release()
                        with task_cond:
                            inflight_tasks -= 1
                            if inflight_tasks == 0:
                                task_cond.notify_all()
                        with job.lock:
                            if job.error is None:
                                job.error = exc
                        stop_event.set()
                        break

                unsubmitted = len(tasks) - submitted
                if unsubmitted > 0:
                    with job.lock:
                        job.remaining -= unsubmitted
                        finalize_now = job.remaining == 0
                    if finalize_now:
                        _finalize_job(job)
                    break
        except BaseException as exc:
            stop_event.set()
            out_q.put(exc)
        finally:
            with task_cond:
                while inflight_tasks > 0:
                    task_cond.wait(timeout=0.1)
            out_q.put(sentinel)

    pending_returns: list[tuple[mmap.mmap, queue.Queue[mmap.mmap] | None, int]] = []

    def _reclaim_pending(*, keep_latest: bool) -> None:
        limit = 1 if keep_latest else 0
        while len(pending_returns) > limit:
            buf, pool_q, slot_bytes = pending_returns.pop(0)
            if sys.getrefcount(buf) == 2:
                if pool_q is not None:
                    pool_q.put(buf)
                else:
                    with contextlib.suppress(BufferError):
                        buf.close()
            elif pool_q is not None:
                pool_q.put(_alloc_anon_mmap(slot_bytes))
            buf = None  # type: ignore[assignment]

    def _drain_out_q() -> None:
        for pending in _drain_queue(out_q):
            if isinstance(pending, tuple) and len(pending) == 5 and pending[1] is not None:
                _return_or_close(pending[1], pending[3])

    coord_thread = threading.Thread(target=coordinator, name="h3-striped-coord", daemon=True)
    coord_thread.start()
    item: Any = None
    buf: mmap.mmap | None = None
    ret_pool: queue.Queue[mmap.mmap] | None = None
    tensor: torch.Tensor | None = None
    try:
        while True:
            item = out_q.get()
            if item is sentinel:
                item = None
                break
            if isinstance(item, BaseException):
                err = item
                item = None
                raise err
            spec, buf, nbytes, ret_pool, slot_bytes = item
            item = None
            if buf is None or nbytes == 0:
                tensor = torch.empty(spec.slice_shape, dtype=spec.dtype)
            else:
                tensor = torch.frombuffer(buf, dtype=torch.uint8, count=nbytes).view(spec.dtype).view(spec.slice_shape)
                pending_returns.append((buf, ret_pool, slot_bytes))
            buf = None
            ret_pool = None
            yield spec, tensor
            tensor = None
            _reclaim_pending(keep_latest=True)
    finally:
        stop_event.set()
        item = None
        buf = None
        ret_pool = None
        tensor = None
        while coord_thread.is_alive():
            _drain_out_q()
            _reclaim_pending(keep_latest=False)
            coord_thread.join(timeout=0.05)
        _drain_out_q()
        io_pool.shutdown(wait=True)
        with fd_lock:
            for fd in open_fds.values():
                os.close(fd)
            open_fds.clear()
        _reclaim_pending(keep_latest=False)
        for pool_q in pools:
            for mm in _drain_queue(pool_q):
                _close_mmap_if_idle(mm)
        pools.clear()
