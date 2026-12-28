# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pytest.importorskip("vllm_ascend")
pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.common.qwen3_code_predictor import CodePredictorBaseModel
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu.layers.fused_code_predictor_npu import (
    FusedPredictorFrameGraph,
    PackedPredictorWeights,
    can_use_fused_predictor_graph,
    fused_rowrms_bisect_topk_gumbel_embed_kernel,
)

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"npu": "A3"}),
    pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU"),
]


def build_synthetic_predictor(device: torch.device, dtype: torch.dtype):
    cp_cfg = SimpleNamespace(
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=5,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=2048,
        num_code_groups=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
    )
    talker_hidden = 2048
    torch.manual_seed(0)

    class SyntheticPredictor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = cp_cfg
            self._num_groups = int(cp_cfg.num_code_groups)
            self.model = CodePredictorBaseModel(cp_cfg, embedding_dim=talker_hidden, use_parallel_embedding=False)
            self.lm_head = nn.ModuleList(
                [nn.Linear(cp_cfg.hidden_size, cp_cfg.vocab_size, bias=False) for _ in range(self._num_groups - 1)]
            )
            self.small_to_mtp_projection = nn.Linear(talker_hidden, cp_cfg.hidden_size, bias=True)
            self.to(device=device, dtype=dtype).eval()
            self._lm_heads_list = list(self.lm_head)
            self._codec_embeds_list = list(self.model.codec_embedding)
            self._compiled_model_fwd = self.model.forward
            self._kv_requested = True
            self._fused_sampling = False
            self._bucket_sizes = [1, 4]
            self._model_dtype = dtype

    return SyntheticPredictor()


def test_fused_bisect_topk_gumbel_embed_matches_reference():
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    torch.manual_seed(123)
    batch, vocab, hidden, steps, groups = 4, 2048, 1024, 15, 16
    inv_temp = 1.0 / 0.9
    eps = 1e-6

    logits = torch.randn(batch, vocab, device=device, dtype=dtype)
    x = torch.randn(batch, hidden, device=device, dtype=dtype)
    uniforms = torch.rand(batch, steps, vocab, device=device, dtype=torch.float32).clamp_(1e-6, 1.0 - 1e-6)
    codes = torch.zeros(batch, groups, device=device, dtype=torch.long)
    emb = torch.randn(vocab, hidden, device=device, dtype=dtype)
    next_x = torch.empty(batch, hidden, device=device, dtype=dtype)

    fused_rowrms_bisect_topk_gumbel_embed_kernel[(batch,)](
        logits,
        x,
        uniforms,
        codes,
        emb,
        next_x,
        inv_temp,
        eps,
        1,
        steps,
        groups,
        K=50,
        V=vocab,
        H=hidden,
        HAS_EMBED=True,
    )

    rstd = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    scaled_ref = (logits.float() * rstd * inv_temp).to(dtype)
    threshold = scaled_ref.topk(50, dim=-1).values[:, -1:]
    masked = scaled_ref.masked_fill(scaled_ref < threshold, float("-inf"))
    ref_code = (masked.float() - torch.log(-torch.log(uniforms[:, 0, :]))).argmax(dim=-1)

    assert torch.equal(codes[:, 1], ref_code)
    assert torch.equal(next_x, emb[ref_code])


def test_fused_predictor_frame_graph_parity_and_determinism():
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    predictor = build_synthetic_predictor(device, dtype)
    assert can_use_fused_predictor_graph(predictor)

    # Plant distinct peaked targets aligned with positive hidden states so both
    # eager reference and fused graph deterministically select expected_codes.
    expected_codes = torch.tensor([17, 203, 511, 1024, 99, 777, 1500, 3, 42, 888, 1999, 64, 321, 654, 987])
    with torch.no_grad():
        for emb in predictor.model.codec_embedding:
            emb.weight.fill_(0.05)
        predictor.small_to_mtp_projection.weight.fill_(0.01)
        predictor.small_to_mtp_projection.bias.fill_(1.0)
        for layer in predictor.model.layers:
            layer.self_attn.o_proj.weight.mul_(0.05)
            layer.mlp.down_proj.weight.mul_(0.05)
        for step_idx, head in enumerate(predictor.lm_head):
            head.weight.zero_()
            head.weight[int(expected_codes[step_idx])].fill_(2.0)

    packed = PackedPredictorWeights(predictor)
    graph = FusedPredictorFrameGraph(packed, batch=4, top_k=50, inv_temperature=1.0 / 0.9)
    graph.capture()

    layer0_code = torch.tensor([11, 22], device=device, dtype=torch.long)
    layer0_embed = torch.ones(2, 1, 2048, device=device, dtype=dtype) * 0.1
    talker_hidden = torch.ones(2, 1, 2048, device=device, dtype=dtype) * 0.1
    uniforms = torch.full((2, 15, 2048), 0.5, device=device, dtype=torch.float32)

    out1 = graph.run_frame(layer0_code, layer0_embed, talker_hidden, uniforms)
    out2 = graph.run_frame(layer0_code, layer0_embed, talker_hidden, uniforms)
    torch.npu.synchronize()

    assert torch.equal(out1, out2)
    assert torch.equal(out1[:, 0], layer0_code)
    assert torch.equal(out1[:, 1:], expected_codes.to(device).unsqueeze(0).expand(2, -1))
    graph.graph.reset()
