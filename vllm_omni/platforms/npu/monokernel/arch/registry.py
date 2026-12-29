# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Architecture rules shared by the standalone builder and NPU workers.

Keep this module usable in an isolated wheel build without importing vLLM or torch.
"""

# Supported Cube grids, largest first. Each Cube needs two Vector cores.
GRIDS = {"2201": (24, 20)}


def require_arch(arch: str) -> str:
    if arch not in GRIDS:
        raise ValueError(f"Unsupported CATLASS MonoKernel architecture {arch!r}. Available: {', '.join(GRIDS)}")
    return arch


def device_arch(name: str) -> str:
    """Select only device families with an implemented kernel, even if others share the ISA."""
    if name.startswith("Ascend950"):
        raise ValueError(f"{name} requires CATLASS architecture 3510, which has no MonoKernel implementation")
    if name.startswith("Ascend910B"):
        model, sep, partition = name.removeprefix("Ascend910B").partition("-")
        if model.isdecimal() and (not sep or partition.isdecimal()):
            return "2201"
    raise ValueError(f"Unsupported MonoKernel device {name!r}. This implementation requires Ascend 910B")


def detect_arch() -> str:
    """Inspect the current device only when the caller requests automatic selection."""
    try:
        import torch
        import torch_npu  # noqa: F401

        name = torch.npu.get_device_name(torch.npu.current_device())
    except (ImportError, AttributeError, OSError, RuntimeError, AssertionError) as exc:
        raise ValueError(
            "Cannot detect the NPU architecture. For an offline build specify --arch or VLLM_OMNI_MONOKERNEL_ARCH."
        ) from exc
    return device_arch(name)
