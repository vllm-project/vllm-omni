# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""An SDPA row must not depend on its batch neighbours under VLLM_BATCH_INVARIANT=1."""

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


@pytest.mark.parametrize(
    "seq_len,num_heads,padding", [(1052, 24, 15), (284, 24, 15), (600, 4, 0)], ids=["512px", "256px", "same_length"]
)
def test_sdpa_row_is_bit_identical_alone_and_in_a_batch(monkeypatch, seq_len, num_heads, padding):
    """Cover Qwen-Image with padded prompts, and shapes whose flash kernel rounds rows by batch size."""
    monkeypatch.setattr("vllm_omni.diffusion.batch_invariance._enabled", True)
    impl = SDPAImpl(num_heads=num_heads, head_size=128, softmax_scale=128**-0.5)
    generator = torch.Generator(device="cuda").manual_seed(0)
    shape = (3, 4, seq_len, num_heads, 128)
    query, key, value = torch.randn(shape, generator=generator, device="cuda").bfloat16().unbind(0)
    mask = torch.ones(4, seq_len, dtype=torch.bool, device="cuda")
    mask[:3, 13 : 13 + padding] = False
    metadata = AttentionMetadata(attn_mask=mask, extra={"attention_mask_mode": "padding"}) if padding else None

    batched = impl.forward_cuda(query, key, value, metadata)

    assert not batched[~mask].any()
    for row, valid in enumerate(mask):
        alone = impl.forward_cuda(*(x[row : row + 1, valid] for x in (query, key, value)))
        assert torch.equal(batched[row : row + 1, valid], alone)


def test_sdpa_compiles_once_for_every_batch_size(monkeypatch):
    """A graph per batch size would reach Dynamo's recompile limit, after which blocks run uncompiled."""
    monkeypatch.setattr("vllm_omni.diffusion.batch_invariance._enabled", True)
    torch.compiler.reset()
    impl = SDPAImpl(num_heads=4, head_size=64, softmax_scale=64**-0.5)
    counter = CompileCounter()
    compiled = torch.compile(impl.forward_cuda, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for batch_size in range(2, 12):
            query, key, value = torch.randn(3, batch_size, 32, 4, 64, device="cuda").bfloat16().unbind(0)
            mask = torch.ones(batch_size, 32, dtype=torch.bool, device="cuda")
            mask[0, 3 : 3 + batch_size] = False
            metadata = AttentionMetadata(attn_mask=mask, extra={"attention_mask_mode": "padding"})
            assert torch.equal(compiled(query, key, value, metadata), impl.forward_cuda(query, key, value, metadata))
    assert counter.frame_count == 1
