# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lazy CUDA host-registration calls; callers own registration lifetimes."""

import ctypes
import os
from functools import cache
from typing import Any

import torch

from vllm_omni.platforms.interface import HostRegistrationFailure


class _PointerAttributes(ctypes.Structure):
    """CUDA 12.8 common prefix with CUDA 13.0's zeroed reserved space."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("device", ctypes.c_int),
        ("device_pointer", ctypes.c_void_p),
        ("host_pointer", ctypes.c_void_p),
        ("reserved", ctypes.c_long * 8),
    ]


class _CudaRuntime:
    """Bind local function objects from vLLM's existing runtime handle."""

    def __init__(self) -> None:
        """Resolve symbols on first use without changing vLLM's function cache."""
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        lib = CudaRTLibrary().lib
        self.functions: dict[str, Any] = {}
        for name, arguments, result in (
            ("cudaDeviceGetAttribute", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.c_int),
            ("cudaHostRegister", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint], ctypes.c_int),
            ("cudaHostUnregister", [ctypes.c_void_p], ctypes.c_int),
            ("cudaPointerGetAttributes", [ctypes.POINTER(_PointerAttributes), ctypes.c_void_p], ctypes.c_int),
            ("cudaGetLastError", [], ctypes.c_int),
            ("cudaGetErrorString", [ctypes.c_int], ctypes.c_char_p),
        ):
            function = lib[name]
            function.argtypes = arguments
            function.restype = result
            self.functions[name] = function

    def call(self, operation: str, *arguments: Any) -> None:
        """Translate CUDA and ctypes failures and consume pending CUDA errors."""
        try:
            result = self.functions[operation](*arguments)
        except Exception as error:
            raise HostRegistrationFailure(f"{operation} failed: {error}") from error
        if result == 0:
            return
        pending = None
        try:
            try:
                reason = self.functions["cudaGetErrorString"](result)
            finally:
                pending = self.functions["cudaGetLastError"]()
        except Exception as error:
            raise HostRegistrationFailure(
                f"{operation} returned {result}; pending CUDA error {pending}; error inspection failed: {error}"
            ) from error
        raise HostRegistrationFailure(f"{operation} returned {result}: {reason!r}; pending CUDA error {pending}")


@cache
def _runtime(pid: int) -> _CudaRuntime:
    """Resolve one adapter per process, including after a fork."""
    try:
        return _CudaRuntime()
    except Exception as error:
        raise HostRegistrationFailure(f"CUDA host-registration runtime unavailable: {error}") from error


@cache
def _support(pid: int, device: int) -> tuple[bool, bool]:
    """Query host-registration capabilities for one process and device."""
    runtime = _runtime(pid)
    writable, read_only = ctypes.c_int(), ctypes.c_int()
    runtime.call("cudaDeviceGetAttribute", ctypes.byref(writable), 99, device)
    runtime.call("cudaDeviceGetAttribute", ctypes.byref(read_only), 113, device)
    return bool(writable.value), bool(read_only.value)


def host_registration_support() -> tuple[bool, bool]:
    """Return current-device support as writable and read-only booleans."""
    try:
        device = torch.accelerator.current_device_index()
    except Exception as error:
        raise HostRegistrationFailure(f"CUDA current-device query failed: {error}") from error
    return _support(os.getpid(), device)


def _validate_integer(value: int, name: str, ctype: type[Any]) -> None:
    """Reject null, negative, noninteger, or overflowing CUDA arguments."""
    if type(value) is not int or not 0 < value < 1 << (ctypes.sizeof(ctype) * 8):
        error = ValueError(f"{name} must be a positive integer fitting {ctype.__name__}")
        raise HostRegistrationFailure(str(error)) from error


def register_host_range(address: int, length: int, *, read_only: bool) -> None:
    """Register a valid host range; its caller must eventually unregister it."""
    _validate_integer(address, "address", ctypes.c_void_p)
    _validate_integer(length, "length", ctypes.c_size_t)
    if address + length > 1 << (ctypes.sizeof(ctypes.c_void_p) * 8):
        error = ValueError("host range exceeds the pointer address space")
        raise HostRegistrationFailure(str(error)) from error
    if type(read_only) is not bool:
        type_error = TypeError("read_only must be a bool")
        raise HostRegistrationFailure(str(type_error)) from type_error
    _runtime(os.getpid()).call("cudaHostRegister", address, length, 8 if read_only else 0)


def unregister_host_range(address: int) -> None:
    """Unregister a host range without changing its backing mapping."""
    _validate_integer(address, "address", ctypes.c_void_p)
    _runtime(os.getpid()).call("cudaHostUnregister", address)


def host_range_is_pinned(address: int) -> bool:
    """Return true only when CUDA identifies the address as Host memory."""
    _validate_integer(address, "address", ctypes.c_void_p)
    attributes = _PointerAttributes()
    _runtime(os.getpid()).call("cudaPointerGetAttributes", ctypes.byref(attributes), address)
    return attributes.type == 1
