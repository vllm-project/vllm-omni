# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Causal/GQA correctness and graph replay for the frame-local KV kernel."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA"),
]


@pytest.mark.parametrize("batch", [1, 3, 64])
@pytest.mark.parametrize("heads,kv_heads,dim", [(16, 8, 128), (8, 8, 64)])
@pytest.mark.parametrize("positions", [[0, 1], [2], [8], [15]])
def test_short_attention_causal_gqa_and_graph(batch, heads, kv_heads, dim, positions):
    from vllm_omni.model_executor.models.common.short_kv_attention import short_kv_attention

    with torch.inference_mode():
        torch.manual_seed(42)
        pos = torch.tensor(positions, device="cuda")
        q = torch.randn(batch, len(positions), heads, dim, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        cache = torch.randn(2, batch + 3, kv_heads, 17, dim, device="cuda", dtype=torch.bfloat16)
        k, v = cache[0, :batch], cache[1, :batch]
        mask = torch.arange(17, device="cuda")[None, :] <= pos[:, None]
        kr = k.float().repeat_interleave(heads // kv_heads, dim=1)
        vr = v.float().repeat_interleave(heads // kv_heads, dim=1)
        scores = (q.float() @ kr.transpose(-1, -2)) * dim**-0.5
        expected = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ vr
        actual = short_kv_attention(q, k, v, pos, dim**-0.5)
        torch.testing.assert_close(actual.float(), expected, atol=0.016, rtol=0.008)

        # Unwritten cache slots must not affect a new frame, even if poisoned.
        k[:, :, max(positions) + 1 :] = torch.nan
        v[:, :, max(positions) + 1 :] = torch.nan
        poisoned = short_kv_attention(q, k, v, pos, dim**-0.5)
        torch.testing.assert_close(poisoned, actual, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = short_kv_attention(q, k, v, pos, dim**-0.5)
        graph.replay()
        torch.testing.assert_close(captured, actual, atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype,cache,short_kv,enabled",
    [
        (torch.bfloat16, True, True, True),
        (torch.bfloat16, True, False, False),
        (torch.bfloat16, False, True, False),
        (torch.float16, True, True, False),
        (torch.float32, True, True, False),
    ],
)
def test_short_kv_projection_layout_before_warmup(monkeypatch, dtype, cache, short_kv, enabled):
    from vllm_omni.model_executor.models.common.qwen3_code_predictor import (
        CodePredictorWrapper,
        CodePredictorWrapperConfig,
    )
    from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSTalkerCodePredictorConfig

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        additional_config={"code_predictor_kv_cache": cache, "code_predictor_short_kv": short_kv},
    )
    predictor = CodePredictorWrapper(
        vllm_config=config,
        cp_config=Qwen3TTSTalkerCodePredictorConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_code_groups=4,
        ),
        wrapper_config=CodePredictorWrapperConfig(),
    ).to(device="cuda", dtype=dtype)
    projections = [layer.self_attn.o_proj for layer in predictor.model.layers]
    weights = [(proj.weight, proj.weight.detach().clone()) for proj in projections]
    warmup_strides = []

    def check_warmup():
        for proj, (param, original) in zip(projections, weights, strict=True):
            assert proj.weight is param
            torch.testing.assert_close(param, original, rtol=0, atol=0)
            warmup_strides.append(param.stride())

    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    monkeypatch.setattr(predictor, "_warmup_buckets", check_warmup)
    predictor._setup_compile()
    assert warmup_strides == [(1, 64) if enabled else (64, 1)] * len(projections)
    if not enabled:
        return

    proj = projections[0]
    inputs = torch.eye(64, device="cuda", dtype=dtype)[:2]
    with torch.no_grad():
        proj(inputs[:1])
        proj(inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            one = proj(inputs[:1])
            two = proj(inputs)
        replacement = -weights[0][1]
        proj.load_state_dict({"weight": replacement})
        graph.replay()
        torch.testing.assert_close(one, replacement[:, :1].T, atol=0, rtol=0)
        torch.testing.assert_close(two, replacement[:, :2].T, atol=0, rtol=0)
