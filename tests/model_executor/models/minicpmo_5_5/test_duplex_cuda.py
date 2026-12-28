# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import UnitSampler
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs

pytestmark = [pytest.mark.core_model, pytest.mark.nvidia_only]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_sampling_graph_preserves_draws_on_device():
    graphs = UnitGraphs("sampling test", 1)
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    options = DuplexOptions()
    rng = torch.Generator(device="cuda").manual_seed(9)
    eager = torch.Generator(device="cuda").manual_seed(42)
    replay = torch.Generator(device="cuda").manual_seed(42)
    for i in range(6):
        logits = torch.randn(248168, dtype=torch.bfloat16, device="cuda", generator=rng)
        logits[sampler.chunk_eos] = -torch.inf
        history = [4, 5, 6, 100 + i]
        token = sampler.text(logits, options, history, (), eager)
        assert sampler.text(logits, options, history, (), replay, graphs) == token
        assert torch.equal(eager.get_state(), replay.get_state())
    assert len(graphs._graphs) == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_camera_replay_after_bicubic_filter_eviction():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import _bicubic_axis

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker.device = torch.device("cuda")
    worker._camera_graphs = UnitGraphs("camera test", 1)
    grid = (4, 6)

    def upload(pixels):
        frame = {"pixel_values": [[pixels]], "camera_grid": grid, "tgt_sizes": [torch.tensor([grid])]}
        return worker._upload_camera_frame(frame)["pixel_values"][0][0]

    original = torch.arange(80 * 112 * 3).byte().reshape(80, 112, 3)
    for _ in range(3):
        upload(original)
    (replay,) = worker._camera_graphs._graphs.values()
    assert len(replay.inputs) == 5
    for size in range(120, 160):
        _bicubic_axis(size, 84, replay.inputs[0].device)
    changed = original.flip(0)
    actual = upload(changed)
    worker._camera_graphs = None
    expected = upload(changed)
    assert torch.equal(actual, expected)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_prefill_graph_distinguishes_padding_alias_from_absent_mask():
    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import (
        FlashAttentionMetadata,
        GDNAttentionMetadata,
        PrefillGraphs,
    )

    graphs = PrefillGraphs(256)
    embeds = torch.ones(2, 4, device="cuda")
    positions = torch.arange(2, device="cuda")
    padding = torch.tensor([False, True], device="cuda")
    flash = FlashAttentionMetadata(
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=2,
        query_start_loc=torch.tensor([0, 2], device="cuda"),
        seq_lens=torch.tensor([2], device="cuda"),
        block_table=torch.zeros(1, 1, device="cuda"),
        slot_mapping=positions,
    )
    gdn = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=2,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=2,
        has_initial_state=padding,
    )
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={"attn": flash, "gdn": gdn}, slot_mapping={})

    def model(*, input_ids, positions, inputs_embeds):
        mask = get_forward_context().is_padding
        return inputs_embeds + 1 if mask is None else inputs_embeds.masked_fill(mask[:, None], 0)

    with override_forward_context(ctx):
        for _ in range(3):
            graphs.run(model, embeds, positions)
        ctx.is_padding = padding
        for _ in range(3):
            actual = graphs.run(model, embeds, positions)
            torch.testing.assert_close(actual, embeds.masked_fill(padding[:, None], 0))
        assert len(graphs.graphs._graphs) == 2
        padding.logical_not_()
        actual = graphs.run(model, embeds, positions)
        torch.testing.assert_close(actual, embeds.masked_fill(padding[:, None], 0))
        ctx.is_padding = None
        torch.testing.assert_close(graphs.run(model, embeds, positions), embeds + 1)
