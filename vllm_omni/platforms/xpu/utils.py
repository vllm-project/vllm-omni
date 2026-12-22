# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import functools
from contextlib import contextmanager
from functools import partial

import torch

from vllm_omni.platforms.interface import supports_xpu_graph as supports_xpu_graph


@contextmanager
def torch_cuda_wrapper():
    # Use partial() so callables differ from torch.xpu.* (Dynamo registration).
    torch.cuda.Stream = torch.xpu.Stream
    torch.cuda.default_stream = partial(torch.xpu.current_stream)
    torch.cuda.current_stream = partial(torch.xpu.current_stream)
    torch.cuda.stream = partial(torch.xpu.stream)
    torch.cuda.set_stream = partial(torch.xpu.set_stream)
    torch.cuda.set_device = partial(torch.xpu.set_device)

    # torch.xpu.Event does not accept the ``blocking`` or ``external`` kwargs
    # that torch.cuda.Event supports (vLLM 0.34 drops both the same way).
    def _xpu_event(*args, blocking=None, external=None, **kwargs):
        return torch.xpu.Event(*args, **kwargs)

    torch.cuda.Event = _xpu_event
    if supports_xpu_graph():
        torch.cuda.graph = partial(torch.xpu.graph)
        torch.cuda.CUDAGraph = torch.xpu.XPUGraph
        torch.cuda.graph_pool_handle = partial(torch.xpu.graph_pool_handle)
        torch.cuda.is_current_stream_capturing = torch.xpu.is_current_stream_capturing
    yield


# How to build deepklox with the Sage V3 kernels, for the "not available" errors of the deepklox ring types.
DEEPKLOX_SAGE_V3_HYBRID_BUILD_HINT = (
    "It needs a deepklox built for Xe3P with DEEPKLOX_ENABLED_KERNELS=sageattn, XPU_BUILD_WITH_XE3P=1 and "
    "DEEPKLOX_SAGEATTN_V3_HYBRID=1."
)
DEEPKLOX_SAGE_V3_PURE_BUILD_HINT = (
    "It needs a deepklox built for Xe3P with DEEPKLOX_ENABLED_KERNELS=sageattn and XPU_BUILD_WITH_XE3P=1."
)


def is_deepklox_unsupported_device_error(error: BaseException) -> bool:
    """Whether a deepklox kernel error says the device is not Xe3P (CRI) or the build lacks V3 Hybrid."""
    message = str(error).lower()
    if "xe3p" in message or "without the sageattention v3 hybrid" in message:
        return True
    return any(word.strip(".,;:()[]{}") == "cri" for word in message.split())


# First IP-version major of Intel Xe3P; Xe2 (BMG) reports 20.
_XE3P_MIN_IP_MAJOR = 35


@functools.cache
def _is_xe3p_device(device_index: int) -> bool:
    # vLLM's own probe (vllm-xpu-kernels), the same one XPUPlatform uses for its Xe3P-only FP8 query.
    try:
        return bool(torch.ops._xpu_C.is_xe3p_arch())
    except (AttributeError, RuntimeError):
        pass
    try:
        version = torch.xpu.get_device_capability(device_index).get("version")
    except Exception:  # noqa: BLE001 - no device / old torch: not Xe3P
        return False
    major = str(version or "").split(".", 1)[0]
    return major.isdigit() and int(major) >= _XE3P_MIN_IP_MAJOR


@torch.compiler.assume_constant_result
def is_xe3p() -> bool:
    """Whether the current device is an Intel Xe3P GPU (DeepKLOX / DeepSymm attention kernels).

    The XPU counterpart of the CUDA ``capability.major >= 10`` checks: False off XPU and on
    Xe2 (BMG) and older, which keep the existing FLASH_ATTN / SDPA, auto-round-lib SAGE_ATTN
    and SDPA-ring paths. Cached per device; call it lazily, never at import. The ring
    attention path calls it inside compiled transformer blocks, so Dynamo evaluates it
    once as a constant instead of tracing the probe.
    """
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_xpu():
        return False
    return _is_xe3p_device(torch.xpu.current_device())
