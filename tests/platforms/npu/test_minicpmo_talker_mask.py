# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o Talker fixed-KV attention on one Ascend 950."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("vllm_ascend")

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms.npu.attention import static_shape_backend as backend
from vllm_omni.platforms.npu.attention import static_shape_decode as decode

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


@pytest.fixture
def attention(monkeypatch):
    """Run the real backend with a small, checkpoint-free paged KV cache."""
    monkeypatch.setattr(backend.AscendAttentionBackendImpl, "__init__", lambda self: None)
    # vLLM-Ascend exposes the layout as an instance flag or a read-only property.
    monkeypatch.setattr(backend.OmniStaticShapeAttentionBackendImpl, "use_bnsd_kv_cache", False, raising=False)
    impl = backend.OmniStaticShapeAttentionBackendImpl.__new__(backend.OmniStaticShapeAttentionBackendImpl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = 12, 2, 64
    impl.scale = impl.head_size**-0.5
    impl.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            model_stage="tts",
            architectures=["MiniCPMO45OmniForConditionalGeneration"],
            dtype=torch.bfloat16,
            max_model_len=256,
        ),
        cache_config=SimpleNamespace(block_size=128),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        speculative_config=SimpleNamespace(num_speculative_tokens=15),
    )
    try:
        yield impl
    finally:
        decode.reset()


@pytest.mark.parametrize("a5", [False, True])
def test_mask_selection_and_padding(monkeypatch, attention, a5):
    monkeypatch.setattr(backend, "is_a5", lambda: a5)
    attention.vllm_config.model_config.model_stage = "llm"
    attention.__init__()
    assert bool(attention._omni_capacity) is not a5
    mask = backend.new_talker_frame_mask(torch.empty(0), 2, 12, 4)
    assert mask.shape == (2, 1 if a5 else 12, 1, 4)
    assert mask.dtype == (torch.bool if a5 else torch.float32)
    decode.emit_mask_refresh(mask, torch.tensor([0, 3]), mask.shape[1], 4)
    blocked = torch.tensor([[False, True, True, True], [False, False, False, True]])
    expected = blocked if a5 else torch.zeros_like(blocked, dtype=torch.float32).masked_fill(blocked, -torch.inf)
    torch.testing.assert_close(mask, expected[:, None, None, :].expand_as(mask))


def test_other_tts_keeps_updatable_graph(monkeypatch, attention):
    attention.vllm_config.model_config.architectures = ["OtherTTS"]
    attention.__init__()
    assert attention._omni_capacity == 0
    stock = object()
    monkeypatch.setattr(backend.AscendAttentionBackendImpl, "full_graph_fia", lambda *_: stock)
    assert attention.full_graph_fia(None, None, None, SimpleNamespace(), None) is stock


@pytest.mark.parametrize("width", [1, 16], ids=["fused-frame", "fixed-kv"])
@torch.inference_mode()
def test_talker_mask_replays_live_lengths(monkeypatch, attention, width):
    attention.__init__()
    assert attention._omni_capacity == 256
    torch.manual_seed(42)
    rows, capacity, block = 2, 256, 128
    query = torch.randn(rows, width, 12, 64, dtype=torch.bfloat16)
    key, value = torch.randn(2, rows, capacity, 2, 64, dtype=torch.bfloat16).unbind()
    q = query.flatten(0, 1).npu()
    k, v = (tensor.reshape(-1, block, 128).npu() for tensor in (key, value))
    table = torch.arange(4, dtype=torch.int32, device="npu").view(rows, -1)
    lengths = torch.tensor([128, 190], dtype=torch.int32, device="npu")
    output = torch.empty_like(q)
    frame_mask = backend.new_talker_frame_mask(q, rows, 12, capacity)
    lse = q.new_empty(1)
    monkeypatch.setattr(attention, "_get_fia_params", lambda *_: (k, v, block, table, None))

    def run():
        if width == 1:
            decode.emit_mask_refresh(frame_mask, lengths, 1, capacity)
            meta = SimpleNamespace(talker_fused_frame=(frame_mask, lse, capacity))
            attention.forward_impl(q, k, v, None, meta, output)
        else:
            meta = SimpleNamespace(
                actual_seq_lengths_q=[width, 2 * width],
                seq_lens_device=lengths,
                static_shape_mask_recorded=False,
                static_shape_pse_recorded=False,
            )
            attention._static_shape_graph_fia(q, k, v, meta, output, table, block, rows * width, capacity)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        run()

    for live in ([127, 129], [191, 256]):
        lengths.copy_(torch.tensor(live, dtype=torch.int32))
        graph.replay()
        limit = torch.tensor(live)[:, None] - width + 1 + torch.arange(width)
        valid = torch.arange(capacity) < limit[:, None, :, None]
        expected = F.scaled_dot_product_attention(
            query.float().transpose(1, 2),
            key.float().transpose(1, 2),
            value.float().transpose(1, 2),
            attn_mask=valid,
            enable_gqa=True,
        )
        torch.testing.assert_close(output.cpu().float(), expected.transpose(1, 2).flatten(0, 1), atol=0.01, rtol=0.01)
