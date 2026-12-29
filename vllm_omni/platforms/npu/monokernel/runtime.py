# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bindings for single-stream CATLASS kernels with a pointer-array ABI."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch

from .arch.registry import GRIDS, device_arch


def select_device(name: str, cube: int, vector: int) -> tuple[str, int]:
    """Resolve the binary target and the largest supported grid for this partition."""
    arch = device_arch(name)
    for count in GRIDS[arch]:
        if cube >= count and vector >= 2 * count:
            return arch, count
    minimum = min(GRIDS[arch])
    raise ValueError(f"{name} requires at least {minimum} Cube and {2 * minimum} Vector cores, got {cube}/{vector}")


@lru_cache(maxsize=16)
def device_config(index: int) -> tuple[str, int]:
    props = torch.npu.get_device_properties(index)
    return select_device(
        torch.npu.get_device_name(index),
        getattr(props, "cube_core_num", 0),
        getattr(props, "vector_core_num", 0),
    )


@lru_cache(maxsize=16)
def load_library(path: Path, arch: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.omni_monokernel_arch.argtypes = ()
    lib.omni_monokernel_arch.restype = ctypes.c_uint32
    actual = lib.omni_monokernel_arch()
    if str(actual) != arch:
        raise ValueError(f"{path} targets CATLASS {actual}, device requires {arch}")
    return lib


class MonoKernelPlan:
    """Own the library and reusable byte workspace on one execution stream."""

    def __init__(self, library: str | Path, device: torch.device):
        import torch_npu

        if device.type != "npu":
            raise ValueError("CATLASS requires an NPU device")
        if device.index is None:
            device = torch.device("npu", torch.npu.current_device())
        arch, self.cores = device_config(device.index)
        self.device = device
        self.stream = torch.npu.current_stream(device)
        self.get_format = torch_npu.get_npu_format
        self.lib = load_library(Path(library).resolve(strict=True), arch)
        self.workspace = torch.empty(0, device=device, dtype=torch.uint8)
        self._raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)

    def reserve(self, nbytes: int) -> torch.Tensor:
        if nbytes < 0:
            raise ValueError("workspace size must be non-negative")
        if nbytes > self.workspace.numel():
            self.workspace = torch.empty(nbytes, device=self.device, dtype=torch.uint8)
        return self.workspace

    def _bind(self, name: str, dimensions: int):
        launch = getattr(self.lib, name + "_v2")
        grid = (self.cores,)
        ptr = ctypes.c_void_p
        launch.argtypes = (ptr, *(ctypes.c_uint32,) * (dimensions + len(grid)), ctypes.POINTER(ptr))
        launch.restype = ctypes.c_int
        return launch, grid

    def _check_stream(self) -> None:
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            raise RuntimeError("use eager mode under inference_mode or no_grad")
        if torch.npu.current_device() != self.device.index or torch.npu.current_stream() != self.stream:
            raise RuntimeError("use the device and stream on which the plan was created")

    def _check(self, tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> None:
        if (
            tensor.shape != shape
            or tensor.device != self.device
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 32
            or self.get_format(tensor) not in ((0, 2) if len(shape) == 4 else (2,))
        ):
            raise ValueError(
                f"expected contiguous 32-byte aligned {dtype} ND tensor {shape} on {self.device}, "
                f"got {tensor.shape} {tensor.dtype} {tensor.stride()}"
            )

    def _submit(self, binding, dims, tensors) -> None:
        if self._raw_stream is None:
            self.stream.synchronize()
            stream = self.stream.npu_stream
        else:
            stream = self._raw_stream(self.device.index)
        self._launch(stream, binding, dims, tensors)

    @staticmethod
    def _launch(stream, binding, dims, tensors) -> None:
        launch, grid = binding
        args = (ctypes.c_void_p * len(tensors))(*(t.data_ptr() if t is not None else None for t in tensors))
        status = launch(stream, *grid, *dims, args)
        if status:
            raise RuntimeError(f"{launch.__name__} failed with code {status}")
