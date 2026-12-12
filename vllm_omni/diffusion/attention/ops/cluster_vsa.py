# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ClusterVSA for SM120. The block map defines attention, including prefix rows."""

import functools
from pathlib import Path
from types import ModuleType

import torch
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


@functools.cache
def _load_kernel() -> ModuleType | None:
    try:
        from torch.utils.cpp_extension import load

        return load(
            name="omni_cluster_vsa_sm120",
            sources=[str(Path(__file__).with_name("cluster_vsa_sm120.cu"))],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"],
            extra_ldflags=["-lcuda"],
        )
    except torch.AcceleratorError:
        raise
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning_once("Could not build ClusterVSA: %s", str(exc))
        return None


@functools.lru_cache(maxsize=32)
def require_cluster_vsa(device: torch.device) -> ModuleType:
    if device.type != "cuda" or current_omni_platform.get_device_capability(device.index) != (12, 0):
        raise ValueError("ClusterVSA requires SM120")
    module = _load_kernel()
    if module is None:
        raise ImportError("ClusterVSA requires Ninja and a CUDA toolkit with sm_120a support")
    return module


def can_use_cluster_vsa(device: torch.device) -> bool:
    """Keep the original provider during graph capture or when compilation is unavailable."""
    if torch.compiler.is_compiling() or current_omni_platform.is_graph_capturing():
        return False
    try:
        require_cluster_vsa(device)
    except (ValueError, ImportError):
        return False
    return True


@torch.library.custom_op("vllm_omni::cluster_vsa", mutates_args=())
def cluster_vsa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    block_sizes: torch.Tensor,
    block_size: int,
    prefix_blocks: int,
) -> torch.Tensor:
    """Apply the logical block map directly to aligned BF16 BSHD tiles."""
    module = require_cluster_vsa(query.device)
    return module.run(query, key, value, block_map, block_sizes, block_size, prefix_blocks)


@cluster_vsa.register_fake
def _fake_cluster_vsa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    block_sizes: torch.Tensor,
    block_size: int,
    prefix_blocks: int,
) -> torch.Tensor:
    return torch.empty_like(query)
