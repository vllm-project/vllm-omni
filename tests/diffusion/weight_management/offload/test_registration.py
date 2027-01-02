# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Platform host-registration contracts without a CUDA device or runtime."""

import ctypes
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from vllm_omni.platforms.interface import HostRegistrationFailure, OmniPlatform, UnspecifiedOmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

SOURCE = Path(__file__).resolve().parents[4] / "vllm_omni/platforms/cuda/host_registration.py"
SPEC = importlib.util.spec_from_file_location("_platform_registration_under_test", SOURCE)
assert SPEC is not None and SPEC.loader is not None
registration = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(registration)


class Function:
    def __init__(self, name, runtime):
        self.name = name
        self.runtime = runtime

    def __call__(self, *arguments):
        runtime = self.runtime
        runtime.calls.append((self.name, arguments))
        if self.name == "cudaGetErrorString":
            if runtime.reason_error:
                raise OSError("error string unavailable")
            return b"test CUDA error"
        if self.name == "cudaGetLastError":
            return 17
        if self.name == "cudaDeviceGetAttribute":
            output, attribute, device = arguments
            ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = runtime.support.get((device, attribute), 1)
        if self.name == "cudaPointerGetAttributes":
            output, address = arguments
            attributes = ctypes.cast(output, ctypes.POINTER(registration._PointerAttributes)).contents
            assert bytes(attributes) == bytes(ctypes.sizeof(attributes))
            attributes.type = runtime.memory_type
            attributes.host_pointer = address
        result = runtime.errors.get(self.name, 0)
        if isinstance(result, Exception):
            raise result
        return result


class Runtime:
    def __init__(self):
        self.calls = []
        self.bindings = {}
        self.errors = {}
        self.support = {}
        self.memory_type = 1
        self.missing = None
        self.reason_error = False

    def __getitem__(self, name):
        if name == self.missing:
            raise AttributeError(name)
        function = Function(name, self)
        self.bindings[name] = function
        return function


@pytest.fixture
def runtime(monkeypatch):
    from vllm.distributed.device_communicators import cuda_wrapper

    fake = Runtime()
    monkeypatch.setattr(cuda_wrapper, "CudaRTLibrary", lambda: SimpleNamespace(lib=fake))
    monkeypatch.setattr(registration.torch.accelerator, "current_device_index", lambda: 0)
    registration._runtime.cache_clear()
    registration._support.cache_clear()
    yield fake
    registration._runtime.cache_clear()
    registration._support.cache_clear()


@pytest.mark.parametrize("platform", [OmniPlatform, UnspecifiedOmniPlatform])
def test_default_platform_is_unsupported_without_runtime(platform, monkeypatch):
    monkeypatch.setattr(registration, "_runtime", lambda pid: pytest.fail("must not load CUDA"))
    assert platform.host_registration_support() == (False, False)
    assert not platform.host_range_is_pinned(123)
    with pytest.raises(NotImplementedError):
        platform.register_host_range(123, 4096, read_only=False)
    with pytest.raises(NotImplementedError):
        platform.unregister_host_range(123)


def test_capabilities_are_cached_per_process_and_device(runtime, monkeypatch):
    runtime.support[(1, 113)] = 0
    monkeypatch.setattr(registration.os, "getpid", lambda: 100)
    assert registration.host_registration_support() == (True, True)
    assert registration.host_registration_support() == (True, True)
    monkeypatch.setattr(registration.torch.accelerator, "current_device_index", lambda: 1)
    assert registration.host_registration_support() == (True, False)
    monkeypatch.setattr(registration.os, "getpid", lambda: 101)
    assert registration.host_registration_support() == (True, False)
    assert [(args[1], args[2]) for name, args in runtime.calls] == [
        (99, 0),
        (113, 0),
        (99, 1),
        (113, 1),
        (99, 1),
        (113, 1),
    ]


def test_false_capabilities_are_normal_and_do_not_register(runtime):
    runtime.support = {(0, 99): 0, (0, 113): 0}
    assert registration.host_registration_support() == (False, False)
    assert [name for name, _ in runtime.calls] == ["cudaDeviceGetAttribute", "cudaDeviceGetAttribute"]


def test_registration_flags_and_pointer_width(runtime):
    address, length = (1 << 40) + 4096, (1 << 33) + 4096
    registration.register_host_range(address, length, read_only=False)
    registration.register_host_range(address, length, read_only=True)
    registration.unregister_host_range(address)
    assert runtime.calls == [
        ("cudaHostRegister", (address, length, 0)),
        ("cudaHostRegister", (address, length, 8)),
        ("cudaHostUnregister", (address,)),
    ]
    expected = {
        "cudaDeviceGetAttribute": ([ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int], ctypes.c_int),
        "cudaHostRegister": ([ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint], ctypes.c_int),
        "cudaHostUnregister": ([ctypes.c_void_p], ctypes.c_int),
        "cudaPointerGetAttributes": ([ctypes.POINTER(registration._PointerAttributes), ctypes.c_void_p], ctypes.c_int),
        "cudaGetLastError": ([], ctypes.c_int),
        "cudaGetErrorString": ([ctypes.c_int], ctypes.c_char_p),
    }
    assert {name: (function.argtypes, function.restype) for name, function in runtime.bindings.items()} == expected


@pytest.mark.parametrize("memory_type, pinned", [(0, False), (1, True), (2, False), (3, False)])
def test_pinned_requires_host_memory_and_zeroes_abi(runtime, memory_type, pinned):
    runtime.memory_type = memory_type
    assert registration.host_range_is_pinned((1 << 40) + 4096) is pinned
    attributes = registration._PointerAttributes
    assert ctypes.sizeof(attributes) == 88
    assert [getattr(attributes, name).offset for name in ("type", "device", "device_pointer", "host_pointer")] == [
        0,
        4,
        8,
        16,
    ]


@pytest.mark.parametrize(
    "operation", ["cudaDeviceGetAttribute", "cudaHostRegister", "cudaHostUnregister", "cudaPointerGetAttributes"]
)
def test_cuda_errors_raise_and_clear_pending_error(runtime, operation):
    runtime.errors[operation] = 5
    actions = {
        "cudaDeviceGetAttribute": registration.host_registration_support,
        "cudaHostRegister": lambda: registration.register_host_range(4096, 4096, read_only=False),
        "cudaHostUnregister": lambda: registration.unregister_host_range(4096),
        "cudaPointerGetAttributes": lambda: registration.host_range_is_pinned(4096),
    }
    with pytest.raises(
        HostRegistrationFailure, match=f"{operation} returned 5:.*test CUDA error.*pending CUDA error 17"
    ):
        actions[operation]()
    assert [name for name, _ in runtime.calls][-2:] == ["cudaGetErrorString", "cudaGetLastError"]
    assert not any(name == "cudaHostUnregister" for name, _ in runtime.calls) or operation == "cudaHostUnregister"


def test_error_string_failure_still_clears_error(runtime):
    runtime.errors["cudaHostRegister"] = 5
    runtime.reason_error = True
    with pytest.raises(HostRegistrationFailure) as caught:
        registration.register_host_range(4096, 4096, read_only=False)
    assert isinstance(caught.value.__cause__, OSError)
    assert "returned 5; pending CUDA error 17" in str(caught.value)
    assert runtime.calls[-1][0] == "cudaGetLastError"


@pytest.mark.parametrize(
    "symbol",
    [
        "cudaDeviceGetAttribute",
        "cudaHostRegister",
        "cudaHostUnregister",
        "cudaPointerGetAttributes",
        "cudaGetLastError",
        "cudaGetErrorString",
    ],
)
def test_missing_symbols_translate_with_cause(runtime, symbol):
    runtime.missing = symbol
    with pytest.raises(HostRegistrationFailure, match="runtime unavailable") as caught:
        registration.host_registration_support()
    assert isinstance(caught.value.__cause__, AttributeError)


def test_load_and_ctypes_failures_preserve_cause(runtime, monkeypatch):
    runtime.errors["cudaHostRegister"] = ctypes.ArgumentError("invalid pointer")
    with pytest.raises(HostRegistrationFailure) as caught:
        registration.register_host_range(4096, 4096, read_only=False)
    assert isinstance(caught.value.__cause__, ctypes.ArgumentError)
    registration._runtime.cache_clear()
    from vllm.distributed.device_communicators import cuda_wrapper

    def fail_load():
        raise OSError("runtime missing")

    monkeypatch.setattr(cuda_wrapper, "CudaRTLibrary", fail_load)
    with pytest.raises(HostRegistrationFailure) as caught:
        registration.host_registration_support()
    assert isinstance(caught.value.__cause__, OSError)


@pytest.mark.parametrize(
    "address,length",
    [(0, 1), (-1, 1), (True, 1), (1.5, 1), (1 << 64, 1), (1, 0), (1, -1), (1, 1 << 64), ((1 << 64) - 1, 2)],
)
def test_invalid_ranges_never_reach_runtime(runtime, address, length):
    with pytest.raises(HostRegistrationFailure) as caught:
        registration.register_host_range(address, length, read_only=False)
    assert isinstance(caught.value.__cause__, ValueError)
    assert runtime.calls == []
    assert runtime.bindings == {}


@pytest.mark.parametrize("operation", [registration.unregister_host_range, registration.host_range_is_pinned])
def test_invalid_address_never_reaches_runtime(runtime, operation):
    with pytest.raises(HostRegistrationFailure):
        operation(-1)
    assert runtime.bindings == {}


def test_cancellation_is_not_translated(runtime):
    class Cancelled(BaseException):
        pass

    def cancel(*args):
        raise Cancelled()

    adapter = registration._runtime(123)
    adapter.functions["cudaHostRegister"] = cancel
    with pytest.raises(Cancelled):
        adapter.call("cudaHostRegister", 4096, 4096, 0)


def test_cuda_platform_delegates_to_adapter(runtime, monkeypatch):
    upstream = ModuleType("vllm.platforms.cuda")
    setattr(upstream, "CudaPlatformBase", type("CudaPlatformBase", (), {}))
    monkeypatch.setitem(sys.modules, "vllm.platforms.cuda", upstream)
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.cuda.host_registration", registration)
    spec = importlib.util.spec_from_file_location(
        "vllm_omni.platforms.cuda._delegates_under_test", SOURCE.with_name("platform.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    CudaOmniPlatform = module.CudaOmniPlatform

    assert CudaOmniPlatform.host_registration_support() == (True, True)
    CudaOmniPlatform.register_host_range(4096, 4096, read_only=True)
    assert CudaOmniPlatform.host_range_is_pinned(4096)
    CudaOmniPlatform.unregister_host_range(4096)
    assert [name for name, _ in runtime.calls] == [
        "cudaDeviceGetAttribute",
        "cudaDeviceGetAttribute",
        "cudaHostRegister",
        "cudaPointerGetAttributes",
        "cudaHostUnregister",
    ]


def test_current_device_failure_and_invalid_access_mode(runtime, monkeypatch):
    def fail_device():
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(registration.torch.accelerator, "current_device_index", fail_device)
    with pytest.raises(HostRegistrationFailure) as caught:
        registration.host_registration_support()
    assert isinstance(caught.value.__cause__, RuntimeError)
    with pytest.raises(HostRegistrationFailure) as caught:
        registration.register_host_range(4096, 4096, read_only=1)
    assert isinstance(caught.value.__cause__, TypeError)
    assert runtime.bindings == {}


def test_import_and_default_support_are_lazy():
    code = """
import sys
from vllm_omni.platforms.interface import OmniPlatform
assert "vllm_omni.platforms.cuda.host_registration" not in sys.modules
import torch
from vllm.distributed.device_communicators import cuda_wrapper

def forbidden(*args, **kwargs):
    raise AssertionError("import/default support must not access CUDA")

cuda_wrapper.CudaRTLibrary = forbidden
torch.accelerator.current_device_index = forbidden
import importlib.util
spec = importlib.util.spec_from_file_location("_platform_registration_import_check", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert OmniPlatform.host_registration_support() == (False, False)
assert not OmniPlatform.host_range_is_pinned(4096)
assert module._runtime.cache_info().currsize == 0
"""
    command = [sys.executable]
    if sys.pycache_prefix is not None:
        command.extend(["-X", f"pycache_prefix={sys.pycache_prefix}"])
    result = subprocess.run([*command, "-c", code, str(SOURCE)], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
