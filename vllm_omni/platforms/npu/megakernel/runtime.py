# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bindings for single-stream CATLASS kernels with a pointer-array ABI."""

import ctypes
import warnings
from functools import lru_cache
from pathlib import Path

import regex as re
import torch


def select_core_count(name: str, cube: int, vector: int) -> int | None:
    """Select a supported A2 grid from the effective resources, including partitions."""
    if not re.fullmatch(r"Ascend910B[0-9]+(?:-[0-9]+)?", name):
        return None
    return next((count for count in (24, 20) if cube >= count and vector >= 2 * count), None)


@lru_cache(maxsize=16)
def core_count(device: torch.device) -> int | None:
    if device.type != "npu" or device.index is None:
        return None
    props = torch.npu.get_device_properties(device.index)
    return select_core_count(
        torch.npu.get_device_name(device.index),
        getattr(props, "cube_core_num", 0),
        getattr(props, "vector_core_num", 0),
    )


@lru_cache(maxsize=16)
def _load_library(path: Path) -> ctypes.CDLL:
    return ctypes.CDLL(str(path))


def supports_launch(library: str | Path, name: str, cores: int | None) -> bool:
    """Check the launch ABI before packing weights or starting a collective."""
    if cores is None:
        return False
    try:
        lib = _load_library(Path(library).resolve(strict=True))
    except OSError as exc:
        # Keep this rank in the availability collective if its local install differs.
        warnings.warn(f"Disabling {name}, failed to load {library}: {exc}", RuntimeWarning, stacklevel=2)
        return False
    return hasattr(lib, name + "_v2") or (cores == 24 and hasattr(lib, name))


class MegaKernelPlan:
    """Own the library and reusable byte workspace on one execution stream."""

    def __init__(self, library: str | Path, device: torch.device):
        import torch_npu

        if device.type == "npu" and device.index is None:
            device = torch.device("npu", torch.npu.current_device())
        cores = core_count(device)
        if cores is None:
            raise ValueError("this build requires Ascend 910B with at least 20 Cube and 40 Vector cores")
        self.cores = cores
        self.device = device
        self.stream = torch.npu.current_stream(device)
        self.get_format = torch_npu.get_npu_format
        self.lib = _load_library(Path(library).resolve(strict=True))
        self.workspace = torch.empty(0, device=device, dtype=torch.uint8)
        self._raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)

    def reserve(self, nbytes: int) -> torch.Tensor:
        if nbytes < 0:
            raise ValueError("workspace size must be non-negative")
        if nbytes > self.workspace.numel():
            self.workspace = torch.empty(nbytes, device=self.device, dtype=torch.uint8)
        return self.workspace

    def _bind(self, name: str, dimensions: int):
        launch = getattr(self.lib, name + "_v2", None)
        grid: tuple[int, ...]
        if launch is None:
            if self.cores != 24:
                raise RuntimeError(f"rebuild {name} for variable core counts")
            launch = getattr(self.lib, name)
            grid = ()
        else:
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
            # 4-D BSND receives the plain NCHW tag (0) on torch-npu.
            or self.get_format(tensor) not in ((0, 2) if len(shape) == 4 else (2,))
        ):
            raise ValueError(
                f"expected contiguous 32-byte aligned {dtype} ND tensor {shape} on {self.device}, "
                f"got {tensor.shape} {tensor.dtype} {tensor.stride()}"
            )

    def _submit(self, binding, dims, tensors, *, synchronize=False) -> None:
        launch, grid = binding
        args = (ctypes.c_void_p * len(tensors))(*(t.data_ptr() if t is not None else None for t in tensors))
        # Raw launches bypass the host task queue. Flush prior producers
        # before handing their addresses to CANN. Never use the NoWait API.
        if synchronize or self._raw_stream is None:
            self.stream.synchronize()
            stream = self.stream.npu_stream
        else:
            stream = self._raw_stream(self.device.index)
        status = launch(stream, *grid, *dims, args)
        if status:
            raise RuntimeError(f"{launch.__name__} failed with code {status}")
