# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixtures shared by the Kandinsky ImageSR port tests: a one-process TP group and an SDPA attention config."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import torch
from vllm.utils.network_utils import get_file_store_init_method


@pytest.fixture
def dist_env(monkeypatch):
    """Initialize single-process vLLM-Omni parallel groups (TP/PP/SP = 1, gloo); they also set up vLLM's groups.

    The VAE's distributed executor needs the vLLM-Omni world group and the parallel linear layers need vLLM's
    tensor-parallel group. Mirrors ``tp1_group`` in ``tests/diffusion/models/wan2_2/
    test_wan22_packed_qkv_quant_mapping.py``.
    """
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    monkeypatch.setattr(
        "vllm.model_executor.layers.linear.dispatch_unquantized_gemm",
        lambda *_args, **_kwargs: default_unquantized_gemm,
    )
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=get_file_store_init_method(),
        backend="gloo",
    )
    try:
        initialize_model_parallel(backend="gloo")
        yield
    finally:
        destroy_model_parallel()
        destroy_distributed_env()


@contextmanager
def sdpa_diffusion_config() -> Iterator[None]:
    """Build attention layers with the TORCH_SDPA backend and no sequence parallelism."""
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, OmniDiffusionConfig

    config = OmniDiffusionConfig(
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    with set_current_diffusion_config(config):
        yield


@pytest.fixture
def reference_rotary(monkeypatch):
    """Round q/k to BF16 after RoPE, as diffusers' ``Kandinsky5AttnProcessor`` does in every dtype.

    The reference casts the rotated query and key to ``torch.bfloat16`` even in an FP32 model, so an FP32
    comparison needs the same rounding on our side. In BF16 inference both sides already round there.
    """
    from vllm_omni.diffusion.models.kandinsky6 import kandinsky6_transformer as k6

    original = k6.apply_rotary
    monkeypatch.setattr(k6, "apply_rotary", lambda x, rope: original(x, rope).to(torch.bfloat16).to(x.dtype))
