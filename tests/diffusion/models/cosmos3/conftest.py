# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch


@pytest.fixture(autouse=True)
def _fresh_dynamo_cache():
    # Multiview tests compile FlexAttention at many geometries. Dynamo's
    # recompile limit is shared by every torch.compile(flex_attention) in the
    # process, so leftover cache entries would make a later model's
    # non-fullgraph compile fall back to eager FlexAttention, which
    # materializes the full fp32 score matrix and OOMs on L4.
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture
def _single_rank_tensor_parallel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide the TP metadata required by vLLM parallel linear layers."""
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from vllm_omni.diffusion.models.cosmos3 import (
        transformer_cosmos3,
        transformer_cosmos3_edge,
    )

    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_cosmos3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_cosmos3_edge, "get_tensor_model_parallel_world_size", lambda: 1)


@pytest.fixture(autouse=True)
def cosmos3_worker_callback_origin(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL", "http://127.0.0.1:8101")
