# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-Omni Talker graph and seeded sampling checks on Ascend."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"npu": "A2"}, num_cards=1)]


@pytest.fixture
def device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU required")
    return torch.device("npu:0")


@torch.inference_mode()
def test_request_uniforms_match_generator_state_through_reordering(device):
    from vllm_omni.platforms.npu.models.seeded_uniforms import SeededUniformCache

    cache = SeededUniformCache()
    actual = torch.empty(4, 15, 2048, device=device, dtype=torch.float32)
    expected = torch.empty_like(actual)
    cached, native = [[torch.Generator(device=device).manual_seed(s) for s in (0, 42, 42)] for _ in range(2)]
    for order in [(0, 1), (2, 1, 0), (2,), (1, 2)]:
        expected.fill_(0.5)
        for step in range(15):
            for row, index in enumerate(order):
                expected[row : row + 1, step].uniform_(1e-20, 1.0 - 1e-20, generator=native[index])
        assert cache.draw(actual, [cached[i] for i in order])
        assert torch.equal(actual, expected)
        assert all(torch.equal(a.get_state(), b.get_state()) for a, b in zip(cached, native, strict=True))
    assert not cache.draw(actual, [cached[0], cached[0]])
    assert not cache.draw(actual, [None])
    assert not cache.draw(actual[:, :1], cached)


@torch.inference_mode()
def test_frame_kv_replay_isolates_padded_rows_and_falls_back_on_policy_change(device):
    from vllm_omni.model_executor.models.common.qwen3_code_predictor import (
        CodePredictorWrapper,
        CodePredictorWrapperConfig,
    )

    config = SimpleNamespace(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        head_dim=64,
        num_key_value_heads=2,
        num_code_groups=4,
        num_hidden_layers=1,
        rms_norm_eps=1e-6,
        vocab_size=128,
    )
    model = (
        CodePredictorWrapper(
            vllm_config=SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_seqs=4),
                additional_config={"code_predictor_npu_frame_kv": True},
            ),
            cp_config=config,
            wrapper_config=CodePredictorWrapperConfig(use_cuda_graphs=True, return_proj_buf=True),
        )
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    model.configure_mtp_execution_buckets([4])
    model._setup_compile()
    graphs = model._npu_kv_graphs
    assert graphs is not None and 4 in graphs.graphs
    first = None
    for rows in (4, 3, 1, 4):
        ids = torch.randint(0, 128, (rows, 1), device=device)
        emb, hidden = torch.randn(2, rows, 1, 128, device=device, dtype=torch.bfloat16)
        noise = torch.rand(rows, 3, 128, device=device, dtype=torch.float32).clamp_min_(1e-20)
        replay = graphs.replay(4, graphs.policy, ids, emb, hidden, noise)
        assert replay is not None
        model._npu_kv_graphs = None
        eager = model(ids, emb, hidden, sample_uniforms=noise)
        model._npu_kv_graphs = graphs
        torch.testing.assert_close(replay, eager, rtol=0, atol=0)
        if first is None:
            first = replay, eager
    torch.testing.assert_close(*first, rtol=0, atol=0)
    assert graphs.replay(4, (1, 1.0, False), ids, emb, hidden, noise) is None
    assert graphs.replay(4, graphs.policy, ids, emb, hidden, None) is None
