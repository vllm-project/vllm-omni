# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded single-GPU streaming of prepacked MAGI-2 FlashInfer weights."""

from __future__ import annotations

import errno
import json
import math
import mmap
import os
import struct
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .flashinfer_moe import require_flashinfer

if TYPE_CHECKING:
    from ...modeling import Magi2MultiHeadMoE

PAIR_LAYOUT = (
    ((512 * 4096, 256), torch.uint8, "U8"),
    ((512 * 32, 8, 32, 4, 4), torch.float8_e4m3fn, "F8_E4M3"),
    ((512 * 512, 1024), torch.uint8, "U8"),
    ((512 * 4, 32, 32, 4, 4), torch.float8_e4m3fn, "F8_E4M3"),
    ((1,), torch.float32, "F32"),
)
_PAIR_BYTES = sum(math.prod(shape) * dtype.itemsize for shape, dtype, _ in PAIR_LAYOUT)
_PAIRS = 8
_RING = 8
_PAGE = 4096
_BLOCK = 4 << 20
_WEIGHT_MULTIPLIER = 1024
_SCALE_BLOCK_SIZE = 16
_Bank = tuple[torch.Tensor, ...]
_reader = threading.local()


def _flashinfer_build() -> str:
    import flashinfer

    version = getattr(flashinfer, "__version__", None)
    commit = getattr(flashinfer, "__git_commit__", None) or getattr(flashinfer, "__git_version__", None)
    if not version or "unknown" in version or not commit or commit == "unknown":
        raise RuntimeError("MAGI-2 NVFP4 requires a FlashInfer build with a version and Git commit")
    from flashinfer.fused_moe.multi_head_latent_moe import api

    if not (
        callable(getattr(api, "_resolve_backend", None))
        and callable(getattr(getattr(api, "_route_cute", None), "split_router_weight", None))
        and callable(getattr(api, "MultiHeadLatentMoEWeights", None))
    ):
        raise RuntimeError(f"FlashInfer {version}@{commit} lacks the MAGI-2 NVFP4 streaming API")
    return f"{version}@{commit}"


def expert_metadata() -> dict[str, str]:
    """Safetensors metadata shared by the offline packer and both streaming modes."""
    return {
        "format": "magi2-flashinfer-nvfp4",
        "format_version": "1",
        "flashinfer_build": _flashinfer_build(),
        "weight_layout": "gate-up-interleaved-e2m1-low-nibble-first",
        "scale_layout": "e4m3-128x64-32x4x4",
        "scale_block_size": str(_SCALE_BLOCK_SIZE),
        "weight_multiplier": str(_WEIGHT_MULTIPLIER),
    }


@dataclass(frozen=True)
class StreamConfig:
    root: Path
    vram_gib: float = 0
    ram_gib: float = 0
    chunk_rows: int = 8192
    preload: bool = False
    w4a16: bool = False

    def __post_init__(self) -> None:
        for name in ("vram_gib", "ram_gib"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value < math.inf:
                raise ValueError(f"magi2_nvfp4_{name} must be a finite non-negative number")
        if type(self.chunk_rows) is not int or self.chunk_rows <= 0:
            raise ValueError("magi2_nvfp4_chunk_rows must be a positive integer")
        if type(self.preload) is not bool:
            raise ValueError("magi2_nvfp4_preload must be a boolean")
        if type(self.w4a16) is not bool:
            raise ValueError("magi2_nvfp4_w4a16 must be a boolean")
        if not (self.root / "dense" / "model.safetensors.index.json").is_file():
            raise ValueError(f"Missing MAGI-2 NVFP4 dense index in {self.root}")


def _dequantize_matrix(packed: torch.Tensor, scales: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Undo FlashInfer's 128-row scale permutation before vLLM's fused CUDA decode."""
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import dequantize_to_dtype

    linear = scales.permute(0, 3, 2, 1, 4).reshape(packed.shape[0], -1)
    return dequantize_to_dtype(
        packed, linear, weight_scale, torch.bfloat16, block_size=_SCALE_BLOCK_SIZE, swizzle=False
    )


def _dequantize_pair(tensors: _Bank, weight_scale: torch.Tensor) -> _Bank:
    gate_up, gate_up_scales, down, down_scales, _ = tensors
    return (
        _dequantize_matrix(gate_up, gate_up_scales, weight_scale).view(512, 4096, 512),
        _dequantize_matrix(down, down_scales, weight_scale).view(512, 512, 2048),
    )


def _allocate(device: torch.device) -> _Bank:
    return tuple(
        torch.empty(shape, dtype=dtype, device=device, pin_memory=device.type == "cpu")
        for shape, dtype, _ in PAIR_LAYOUT
    )


def _pread(fd: int, pos: int, data: memoryview) -> None:
    while data:
        n = os.preadv(fd, [data], pos)
        if not n:
            raise EOFError("Truncated MAGI-2 NVFP4 tensor")
        pos += n
        data = data[n:]


def _aligned_read(fd: int, pos: int, data: memoryview) -> None:
    if not hasattr(_reader, "scratch"):
        _reader.scratch = mmap.mmap(-1, _BLOCK)
    buf = memoryview(_reader.scratch)[: len(data)]
    _pread(fd, pos, buf)
    data[:] = buf


def _offsets(path: Path) -> list[list[int]]:
    """Validate every range once, before starting any asynchronous copies."""
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        if length > 1 << 20:
            raise ValueError(f"Invalid MAGI-2 NVFP4 header size in {path}")
        header = json.loads(f.read(length))
        size = os.fstat(f.fileno()).st_size
    metadata = header.get("__metadata__")
    for key, expected in expert_metadata().items():
        if not isinstance(metadata, dict) or metadata.get(key) != expected:
            raise ValueError(
                f"Incompatible MAGI-2 NVFP4 {key} in {path} (expected {expected!r}). "
                "Repack the BF16 checkpoint with the current FlashInfer build."
            )
    offsets = []
    ranges = []
    for pair in range(_PAIRS):
        positions = []
        for i, (shape, dtype, tag) in enumerate(PAIR_LAYOUT):
            name = f"{pair}.{i}"
            field = header.get(name, {})
            start, end = field.get("data_offsets", (-1, -1))
            if (
                field.get("dtype") != tag
                or field.get("shape") != list(shape)
                or type(start) is not int
                or type(end) is not int
                or start < 0
                or end - start != math.prod(shape) * dtype.itemsize
            ):
                raise ValueError(f"Invalid MAGI-2 NVFP4 tensor {name} in {path}")
            positions.append(8 + length + start)
            ranges.append((start, end))
        offsets.append(positions)
    cursor = 0
    for start, cursor_end in sorted(ranges):
        if cursor != start:
            raise ValueError(f"Overlapping or missing NVFP4 data in {path}")
        cursor = cursor_end
    if cursor + 8 + length != size:
        raise ValueError(f"Unexpected MAGI-2 NVFP4 file size in {path}")
    return offsets


def _read_pair(path: Path, offsets: list[int], dst: _Bank, pool: ThreadPoolExecutor) -> bool:
    views = [memoryview(t.view(torch.uint8).numpy()).cast("B") for t in dst]
    with path.open("rb") as f:
        _pread(f.fileno(), offsets[-1], views[-1])
        if not 0 <= dst[-1].item() < math.inf:
            raise ValueError(f"Invalid MAGI-2 NVFP4 activation bound in {path}")

        def read(fd: int, *, direct: bool = False) -> None:
            pending = []
            try:
                for pos, view, tensor in zip(offsets[:-1], views[:-1], dst[:-1], strict=True):
                    reader = _aligned_read if direct and tensor.data_ptr() % _PAGE else _pread
                    for j in range(0, len(view), _BLOCK):
                        pending.append(pool.submit(reader, fd, pos + j, view[j : j + _BLOCK]))
            finally:
                wait(pending)
            for task in pending:
                task.result()

        if hasattr(os, "O_DIRECT") and all(pos % _PAGE == 0 for pos in offsets[:-1]):
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                try:
                    read(fd, direct=True)
                finally:
                    os.close(fd)
                return True
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                    raise
        read(f.fileno())
        return False


def _cache_rank(index: int, layers: int) -> int:
    layer, pair = divmod(index, _PAIRS)
    return (_PAIRS - 1 - pair) * layers + layer


class NVFP4Stream:
    """One producer fills a host ring. Two device slots overlap H2D with compute.

    The ring and caches are shared by all layers of one sequential transformer,
    outside nn.Module storage so layerwise offload only sees the dense weights.
    """

    def __init__(self, config: StreamConfig, layers: tuple[int, ...], device: torch.device):
        self.config = config
        self.device = device
        self.paths = [config.root / "experts" / f"layer-{i:02}.safetensors" for i in layers]
        self.offsets = [positions for path in self.paths for positions in _offsets(path)]
        self.weight_scale = (
            torch.full((), 1 / _WEIGHT_MULTIPLIER, device=device, dtype=torch.float32) if config.w4a16 else None
        )
        self.gpu_limit = int(config.vram_gib * (1 << 30)) // _PAIR_BYTES
        self.ram_limit = int(config.ram_gib * (1 << 30)) // _PAIR_BYTES
        self.ram: dict[int, _Bank] = {}
        self.gpu: dict[int, tuple[_Bank, torch.Event]] = {}
        self.host_slots: dict[int, _Bank] = {}
        self.device_slots: dict[int, _Bank] = {}
        self.copied: dict[int, torch.Event] = {}
        self.consumed: dict[int, torch.Event] = {}
        self.pending: dict[int, Future] = {}
        self.readers = ThreadPoolExecutor(8, thread_name_prefix="magi2-read")
        self.producer = ThreadPoolExecutor(1, thread_name_prefix="magi2-prefetch")
        self.accel = torch.get_device_module(device)
        self.transfer = self.accel.Stream(device=device)
        _, self.run = require_flashinfer()
        self.disk_pairs = self.direct_pairs = 0
        self.closed = False
        self.next_index = -1

    def stats(self) -> dict[str, int]:
        return dict(
            disk_pairs=self.disk_pairs,
            direct_pairs=self.direct_pairs,
            vram_pairs=len(self.gpu),
            ram_pairs=len(self.ram),
        )

    @torch.inference_mode()
    def _fetch(self, index: int, copied: torch.Event | None) -> _Bank:
        rank = _cache_rank(index, len(self.paths))
        retain = self.gpu_limit <= rank < self.gpu_limit + self.ram_limit
        slot = index % _RING
        with self.accel.device(self.device):
            if retain:
                src = _allocate(torch.device("cpu"))
            else:
                if copied is not None:
                    copied.synchronize()
                if slot not in self.host_slots:
                    self.host_slots[slot] = _allocate(torch.device("cpu"))
                src = self.host_slots[slot]
            direct = _read_pair(self.paths[index // _PAIRS], self.offsets[index], src, self.readers)
            self.disk_pairs += 1
            self.direct_pairs += int(direct)
            if retain:
                self.ram[index] = src
            return src

    def _prefetch(self, index: int) -> None:
        if index < len(self.offsets) and index not in self.gpu and index not in self.ram:
            self.pending[index] = self.producer.submit(self._fetch, index, self.copied.get(index % _RING))

    @torch.inference_mode()
    def _stage(self, index: int) -> tuple[_Bank, torch.Event]:
        if index in self.gpu:
            dst, ready = self.gpu[index]
        else:
            src = self.pending.pop(index).result() if index in self.pending else self.ram[index]
            slot = index % 2
            with self.accel.stream(self.transfer):
                keep = _cache_rank(index, len(self.paths)) < self.gpu_limit
                if keep:
                    dst = _allocate(self.device)
                else:
                    if slot not in self.device_slots:
                        self.device_slots[slot] = _allocate(self.device)
                    dst = self.device_slots[slot]
                    if slot in self.consumed:
                        self.transfer.wait_event(self.consumed[slot])
                for target, source in zip(dst, src, strict=True):
                    target.copy_(source, non_blocking=True)
                ready = self.transfer.record_event()
                self.copied[index % _RING] = ready
                if keep:
                    self.gpu[index] = (dst, ready)
        return dst, ready

    def preload(self) -> None:
        """Fill only the requested caches at model load, without executing a step."""
        if self.closed or self.pending or self.next_index != -1:
            raise RuntimeError("MAGI-2 expert preload must run before the first forward")
        for index in range(len(self.offsets)):
            rank = _cache_rank(index, len(self.paths))
            if rank >= self.gpu_limit + self.ram_limit or index in self.gpu or index in self.ram:
                continue
            if rank < self.gpu_limit:
                self._prefetch(index)
                self._stage(index)
            else:
                self._fetch(index, None)
        self.transfer.synchronize()

    def _reset(self) -> None:
        for future in self.pending.values():
            future.cancel()
        wait(self.pending.values())
        self.pending.clear()
        self.next_index = -1
        self.transfer.synchronize()
        for event in self.consumed.values():
            event.synchronize()
        self.copied.clear()
        self.consumed.clear()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._reset()
        finally:
            self.producer.shutdown()
            self.readers.shutdown()
            self.device_slots.clear()
            self.host_slots.clear()
            self.ram.clear()
            self.gpu.clear()

    def forward(self, layer: int, bank: Magi2MultiHeadMoE, x: torch.Tensor) -> torch.Tensor:
        from flashinfer.fused_moe.multi_head_latent_moe import api

        if self.closed or x.device != self.device:
            raise RuntimeError("MAGI-2 NVFP4 stream is closed or on the wrong device")
        start = layer * _PAIRS
        try:
            if self.next_index != start:
                if self.pending:
                    self._reset()
                for index in range(start, start + _RING):
                    self._prefetch(index)
            compute = self.accel.current_stream(x.device)
            outputs = torch.empty_like(x)
            for pair in range(_PAIRS):
                index = start + pair
                tensors, ready = self._stage(index)
                self._prefetch(index + _RING)
                compute.wait_event(ready)
                heads = slice(pair * 2, pair * 2 + 2)
                router = bank.router.weight.view(16, 256, 512)[heads]
                bias = bank.router.expert_bias.view(16, 256)[heads]
                try:
                    if self.weight_scale is not None:
                        tensors = _dequantize_pair(tensors, self.weight_scale)
                    weights = api.MultiHeadLatentMoEWeights(
                        api._resolve_backend("auto", 512, 2048, 256, x.device),
                        api._route_cute.split_router_weight(router),
                        tensors,
                        2048,
                        quantization="bf16" if self.config.w4a16 else "nvfp4",
                    )
                    for begin in range(0, len(x), self.config.chunk_rows):
                        rows = slice(begin, begin + self.config.chunk_rows)
                        outputs[rows, heads] = self.run(
                            x[rows, heads].contiguous(), weights, bias, top_k=bank.top_k, route_scale=bank.route_scale
                        )
                    del weights, tensors
                finally:
                    self.consumed[index % 2] = compute.record_event()
            self.next_index = start + _PAIRS
            return outputs
        except BaseException:
            self._reset()
            raise
