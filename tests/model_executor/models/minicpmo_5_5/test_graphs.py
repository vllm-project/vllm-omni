# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_5_5.causal_graphs import _istft, _prepare_hift
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import encode_uniform_frames
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs, _Replay

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("fp16", [False, True])
def test_causal_hift_materializes_filters_before_cast(fp16):
    hift = torch.nn.Module()
    hift.conv_pre = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(4, 4, 3))
    hift.conv_post = torch.nn.Conv1d(4, 2, 3)
    hift.ups = torch.nn.ModuleList([torch.nn.ConvTranspose1d(4, 4, 3)])
    hift.source_downs = torch.nn.ModuleList()
    hift.source_resblocks = torch.nn.ModuleList()
    hift.resblocks = torch.nn.ModuleList()
    hift.f0_predictor = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(4, 1, 3)).double()
    hift.eval()
    with torch.inference_mode():
        original = hift.conv_pre.weight.clone()
        pitch = hift.f0_predictor.weight.clone()
        prepared = _prepare_hift(hift, hift_fp16=fp16)
    assert not torch.nn.utils.parametrize.is_parametrized(prepared.conv_pre, "weight")
    dtype = torch.half if fp16 else torch.float32
    assert prepared.ups[0].weight.dtype == prepared.conv_post.bias.dtype == dtype
    torch.testing.assert_close(prepared.conv_pre.weight, original.to(dtype), atol=0, rtol=0)
    torch.testing.assert_close(prepared.f0_predictor.weight, pitch, atol=0, rtol=0)
    torch.testing.assert_close(hift.conv_pre.weight, original, atol=0, rtol=0)


@pytest.mark.parametrize("frames", [13, 121, 6001])
def test_causal_hift_centered_istft_matches_torch(frames):
    magnitude = torch.rand(2, 9, frames) * 110
    phase = torch.rand_like(magnitude)
    window = torch.hann_window(16)
    clipped = magnitude.clamp_max(100)
    spectrum = torch.complex(clipped * phase.cos(), clipped * phase.sin())
    ref = torch.istft(spectrum, 16, 4, window=window)
    torch.testing.assert_close(_istft(magnitude, phase, window, 4), ref)


def test_replay_owns_stream_state_and_refreshes_every_input():
    ids, history = torch.empty(4), torch.empty(4)
    scratch = torch.zeros(8)
    graph = SimpleNamespace(replay=lambda: torch.add(ids, history, out=scratch[::2]))
    replay = _Replay(graph, (ids, history), (scratch[::2],))
    (first,) = replay.run((torch.arange(4), torch.ones(4)))
    (second,) = replay.run((torch.zeros(4), torch.full((4,), 9)))
    torch.testing.assert_close(first, torch.arange(4.0) + 1)
    torch.testing.assert_close(second, torch.full((4,), 9.0))
    assert first.is_contiguous()


def test_vision_graph_skips_different_grids_with_equal_patch_count():
    frames = [torch.zeros(3, 14, 448)] * 2
    grids = torch.tensor([[4, 8], [8, 4]])
    model = SimpleNamespace(config=SimpleNamespace(insert_layer_id=1))
    assert encode_uniform_frames(model, frames, grids, UnitGraphs("test", 1)) is None


def test_prefill_eligibility_requires_known_layout_and_stateless_metadata():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import (
        FlashAttentionMetadata,
        GDNAttentionMetadata,
        _eligible_prefill,
    )

    flash = FlashAttentionMetadata(
        num_actual_tokens=48,
        max_query_len=24,
        max_seq_len=1234,
        query_start_loc=torch.tensor([0, 24, 48]),
        seq_lens=torch.tensor([537, 1234]),
        block_table=torch.empty(2, 32),
        slot_mapping=torch.arange(48),
    )
    gdn = GDNAttentionMetadata(
        num_prefills=2,
        num_prefill_tokens=48,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=48,
    )
    assert _eligible_prefill([flash, gdn], 48)
    assert not _eligible_prefill([replace(flash, max_query_len=25), gdn], 48)
    assert not _eligible_prefill([flash, replace(gdn, num_prefills=1, num_decodes=1)], 48)
    assert not _eligible_prefill([flash, replace(gdn, checkpoint=object())], 48)
    assert not _eligible_prefill([flash, gdn], 49)
    assert not _eligible_prefill([flash], 48)
    mixed = replace(flash, max_query_len=32, query_start_loc=torch.tensor([0, 16, 48]))
    assert _eligible_prefill([mixed, gdn], 48, (16, 32))
    assert not _eligible_prefill([mixed, gdn], 48, ())
    assert not _eligible_prefill([mixed, gdn], 48, (17, 31))
    assert not _eligible_prefill([mixed, gdn], 48, (17, 32))
    assert not _eligible_prefill([replace(mixed, max_query_len=47), gdn], 48, (1, 47))
