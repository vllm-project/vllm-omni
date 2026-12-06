# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check exact-length FIA replay across consecutive steps and request boundaries."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"npu": "A2"}, num_cards=1)]


def make_attention_case():
    torch_npu = pytest.importorskip("torch_npu")
    from vllm_ascend.compilation.updatable_graph import register_task

    class KVLength:
        def resolve(self, length):
            return {"actual_seq_lengths_kv": list(length)}

    provider = KVLength()
    capacity = 32
    device = "npu:0"
    opts = dict(num_heads=1, num_key_value_heads=1, input_layout="BSND", scale=0.125)
    query = torch.ones(1, 1, 1, 64, device=device, dtype=torch.bfloat16)
    key = torch.ones(1, capacity, 1, 64, device=device, dtype=query.dtype)
    value = torch.arange(capacity, device=device).to(query.dtype).view(1, -1, 1, 1).expand_as(key).contiguous()
    workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
        query, key, value, actual_seq_lengths_kv=[capacity], **opts
    )

    def compute(q, length):
        results = []
        for _ in range(2):
            out = torch_npu._npu_fused_infer_attention_score_infer_output(
                q, value, input_layout="BSND", num_heads=1, num_key_value_heads=1
            )
            kwargs = dict(
                query=q, key=key, value=value, actual_seq_lengths_kv=[length], workspace=workspace, out=list(out)
            )
            register_task(torch_npu.npu_fused_infer_attention_score.out, {**opts, **kwargs}, provider)
            results.append(out[0])
        return tuple(results)

    return query, compute, capacity


@torch.inference_mode()
def test_attention_prefetch_matches_eager():
    query, compute, capacity = make_attention_case()
    runner = NPUExactGraphRunner(max_graphs=2, attention_update_workers=2, kv_capacity=capacity)
    for positions in ([3, 4, 5, 6, 7, 8], [2, 3, 4, capacity]):
        for length in positions:
            observed = runner.run("decode", (query,), (), lambda q: compute(q, length), kv_length=length)
            expected = compute(query, length)
            for replay, eager in zip(observed, expected, strict=True):
                torch.testing.assert_close(replay, eager, rtol=0, atol=0)
        runner.finish_request()
    assert runner.stats == {"captures": 2, "hits": 8, "failed": 0}
