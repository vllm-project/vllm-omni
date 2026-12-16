# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.yue2.yue2 import (
    ABC_END,
    CODEC_OFFSET,
    CODEC_SIZE,
    MUSIC_END,
    PHASE_VOCAB,
    VOCAB_SIZE,
    FullHistorySamplerGraph,
    _count_full_history,
    sample_rows,
)

pytestmark = [pytest.mark.core_model, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize(
    ("phase", "end", "token", "out_of_range"),
    [("abc", ABC_END, 12, MUSIC_END), ("semantic", MUSIC_END, CODEC_OFFSET, CODEC_OFFSET + CODEC_SIZE)],
)
def test_full_history_counts_match_torch(phase, end, token, out_of_range):
    vocab = PHASE_VOCAB[phase]
    history = torch.tensor(
        [[end, token, token, out_of_range, -1], [token, token, end, out_of_range, token]], dtype=torch.long
    )
    slots = torch.tensor([1, 0, 1])
    lengths = torch.tensor([4, 5, 2])
    starts = torch.tensor([2, 0, 2])
    columns = vocab.history_columns(history, slots, lengths, starts, width=history.shape[1])
    expected = torch.zeros((slots.numel(), vocab.num_cols + 1), dtype=torch.int32)
    expected.scatter_add_(1, columns, torch.ones_like(columns, dtype=torch.int32))

    counts = _count_full_history(vocab, history.cuda(), slots.cuda(), lengths.cuda(), starts.cuda())
    torch.testing.assert_close(counts.cpu(), expected[:, :-1])
    assert counts[0, vocab.end_col].item() == 1
    assert counts[1, vocab.col(token)].item() == 2


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_full_history_graph_replays_a_smaller_batch():
    device = torch.device("cuda")
    vocab = PHASE_VOCAB["semantic"]
    preferred, alternative = CODEC_OFFSET, CODEC_OFFSET + 1
    history = torch.tensor([[preferred, preferred], [preferred, alternative]], device=device)
    logits = torch.full((2, VOCAB_SIZE), -100.0, device=device)
    logits[:, preferred] = 3
    logits[:, alternative] = 2
    slots = torch.tensor([0, 0], device=device)
    lengths = torch.tensor([2, 2], device=device)
    starts = torch.tensor([0, 0], device=device)
    generator = torch.Generator(device=device).manual_seed(7)
    graph = FullHistorySamplerGraph(vocab, 2, VOCAB_SIZE, logits.dtype, (0.0, 1.0, 1, 2.0), device, None, history)

    graph.update_history(slots, lengths, starts)
    ids, bad = graph(logits, None, None, [generator, generator])
    assert ids.tolist() == [alternative, alternative]
    assert not bad.any()

    # Switch request slots and exclude the prompt token from the new history.
    new_slots = torch.tensor([1], device=device)
    new_starts = torch.tensor([1], device=device)
    graph.update_history(new_slots, lengths[:1], new_starts)
    ids, bad = graph(logits[:1], None, None, [generator])
    expected_ids, expected_bad = sample_rows(
        logits[:1],
        vocab,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        repetition_penalty=2.0,
        window_cols=None,
        block_end=None,
        generators=[generator],
        full_history=(history, new_slots, lengths[:1], new_starts),
    )
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(bad, expected_bad)
    assert ids.tolist() == [preferred]
    # The inactive row still has its old logits and slot. It must replay
    # without the old request's penalty.
    assert graph.ids[1:].tolist() == [preferred]
