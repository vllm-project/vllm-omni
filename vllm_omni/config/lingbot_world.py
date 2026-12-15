# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm_omni.config.stage_config import DeployConfig

_PROFILE_KEY = "stage_0_lingbot_profile"
_AUTOMATIC_PROFILES = {
    "cuda": {2: "sm90_sp2", 4: "sm90_sp4"},
    "rocm": {2: "bf16_sp2"},
    "npu": {4: "a2_sp4", 8: "a2_sp8"},
}
_EXPLICIT_TOPOLOGY = {
    "devices",
    "parallel_config",
    "tensor_parallel_size",
    "sequence_parallel_size",
    "ulysses_degree",
    "ring_degree",
    "cfg_parallel_size",
    "pipeline_parallel_size",
    "data_parallel_size",
    "vae_patch_parallel_size",
    "num_replicas",
}
_LEGACY_OFFLOAD_FLAGS = (
    "enable_cpu_offload",
    "enable_layerwise_offload",
    "enable_distributed_layerwise_offload",
    "enable_submodule_offload",
)
_SM90_HEAD_SIZE = 128


def declares_topology(sections: Any) -> bool:
    """Whether deploy YAML sections set devices, replicas or a parallel layout."""
    for section in sections or ():
        if not isinstance(section, dict):
            continue
        for block in (section, section.get("runtime"), section.get("engine_args"), section.get("engine_extras")):
            if isinstance(block, dict) and any(block.get(key) is not None for key in _EXPLICIT_TOPOLOGY):
                return True
    return False


def rejects_fast_path(
    deploy: DeployConfig,
    platform_overrides: list[dict[str, Any]],
    cli_overrides: dict[str, Any] | None,
) -> bool:
    """Whether stage 0 resolves to a LoRA adapter, weight transfer or CPU offload.

    The SP fast path refuses the first two and needs resident weights, so an
    offload request keeps the baseline. Offload counts once every layer is
    merged: a cleared ``diffusion_offload_config`` or a false legacy flag does
    not.
    """
    cli = cli_overrides if cli_overrides is not None else {}
    stage = next((stage for stage in deploy.stages if stage.stage_id == 0), None)

    def effective(field: str) -> Any:
        value = getattr(stage, field, None)
        if value is None and stage is not None:
            value = stage.engine_extras.get(field)
        for overrides in platform_overrides:
            for layer in (overrides.get("engine_extras"), overrides):
                if isinstance(layer, dict) and field in layer:
                    value = layer[field]
        for key in (field, f"stage_0_{field}"):
            if cli.get(key) is not None:
                value = cli[key]
        return value

    transfer = effective("weight_transfer_config")
    if transfer is None:
        transfer = deploy.weight_transfer_config
    return (
        bool(effective("lora_path"))
        or transfer is not None
        or effective("diffusion_offload_config") is not None
        or any(effective(flag) for flag in _LEGACY_OFFLOAD_FLAGS)
    )


def _nvml_cuda_platform():
    from vllm.platforms import current_platform
    from vllm.platforms.cuda import NvmlCudaPlatform

    return current_platform if isinstance(current_platform, NvmlCudaPlatform) else None


def _paged_fa_version() -> int:
    """FlashAttention version the worker's paged attention will resolve.

    Only reached on an NVML-backed CUDA platform, whose capability query does
    not initialize CUDA in this process. FA2 disables the 160-token superpages
    that the SM90 profiles depend on.
    """
    from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import _resolve_fa_version

    return _resolve_fa_version(_SM90_HEAD_SIZE)


def _compatible_cuda_count() -> int:
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and "," not in mask:
        return 0
    try:
        from vllm.utils.import_utils import import_pynvml

        nvml_error = import_pynvml().NVMLError
    except (ImportError, AttributeError, OSError):
        return 0
    try:
        platform = _nvml_cuda_platform()
        if platform is None:
            return 0
        count = platform.device_count()
        if count not in _AUTOMATIC_PROFILES["cuda"]:
            return 0
        for device in range(count):
            if platform.get_device_capability(device) != (9, 0):
                return 0
        from vllm_omni.experimental.ar_diffusion.kv_cache.sage_sp2 import _sage_ops

        _sage_ops()
        if _paged_fa_version() not in (3, 4):
            return 0
    except (nvml_error, ImportError, OSError, RuntimeError, ValueError):
        return 0
    return count


def _compatible_npu_count() -> int:
    from vllm_omni.platforms import current_omni_platform

    try:
        count = current_omni_platform.get_device_count()
        if count not in _AUTOMATIC_PROFILES["npu"]:
            return 0
        from torch_npu import npu

        for device in range(count):
            name = npu.get_device_name(device)
            if not isinstance(name, str) or not name.startswith("Ascend910B"):
                return 0
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError):
        return 0
    return count


def _automatic_profile(platform: str | None) -> str | None:
    if platform is None or platform not in _AUTOMATIC_PROFILES:
        return None
    if platform == "cuda":
        count = _compatible_cuda_count()
    elif platform == "npu":
        count = _compatible_npu_count()
    else:
        from vllm_omni.platforms import current_omni_platform

        count = current_omni_platform.get_device_count()
    return _AUTOMATIC_PROFILES[platform].get(count)


def select_profile(
    platforms: dict[str, Any],
    platform: str | None,
    cli_overrides: dict[str, Any] | None,
    *,
    allow_auto: bool,
) -> list[dict[str, Any]]:
    profiles_by_platform = {
        name: section["lingbot_profiles"] for name, section in platforms.items() if "lingbot_profiles" in section
    }
    if not profiles_by_platform:
        return []
    overrides = cli_overrides if cli_overrides is not None else {}
    profiles = profiles_by_platform.get(platform or "", {})
    if _PROFILE_KEY in overrides:
        explicit = overrides.pop(_PROFILE_KEY)
        if explicit == "single":
            return []
        if platform in (None, "", "cpu", "unspecified"):
            profiles = {name: profile for group in profiles_by_platform.values() for name, profile in group.items()}
        if not isinstance(explicit, str) or explicit not in profiles:
            options = ", ".join(sorted({"single", *profiles}))
            raise ValueError(f"Invalid LingBot profile {explicit!r} for platform {platform!r}; choose from {options}.")
        return profiles[explicit]["stages"]
    if (
        not allow_auto
        or not profiles
        or any(overrides.get(key) is not None for field in _EXPLICIT_TOPOLOGY for key in (field, f"stage_0_{field}"))
    ):
        return []
    profile = _automatic_profile(platform)
    return profiles[profile]["stages"] if profile in profiles else []
