# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.ace_music_flash.logits_processors import StageWindowPenaltyLogitsProcessor

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.mark.parametrize("window_width", [1, 50, 100])
def test_window_penalty_mixed_draft_rows(window_width):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(578)
    history = StagedWriteTensor((4, 192), torch.int32, device, uva_instead_of_gpu=True)
    history.gpu.copy_(torch.randint(0, 17, (4, 192), generator=generator, device=device, dtype=torch.int32))
    states = SimpleNamespace(
        device=device,
        max_num_reqs=4,
        all_token_ids=history,
        prompt_len=SimpleNamespace(np=np.array([0, 37, 64, 70])),
    )
    processor = StageWindowPenaltyLogitsProcessor(None, states)
    for slot, width, penalty, stage_history in (
        (0, window_width, 1.2, 0),
        (1, 0, 1.005, 0),
        (2, window_width, 1.005, 10),
        (3, max(1, window_width // 2), 1.7, 36),
    ):
        processor.add_request(
            slot,
            SimpleNamespace(
                extra_args={"ace_window": width, "ace_penalty": penalty, "ace_stage_history": stage_history}
            ),
        )
    processor.apply_staged_writes()

    slots = [0, 1, 2, 2, 2, 3, 3]
    ctx = SimpleNamespace(
        idx_mapping_np=np.arange(4),
        expanded_idx_mapping=torch.tensor(slots, device=device, dtype=torch.int32),
        pos=torch.tensor([0, 78, 56, 57, 58, 146, 147], device=device),
        expanded_local_pos=torch.tensor([0, 0, 0, 1, 2, 0, 1], device=device, dtype=torch.int32),
        input_ids=torch.tensor([0, 3, 1, 1, 0, 6, 7], device=device, dtype=torch.int32),
    )
    logits = torch.randn(len(slots), 256, generator=generator, device=device)
    logits[:, 7] = -torch.inf
    assert processor._use_cuda_kernel
    actual = processor.apply(logits.clone(), ctx)
    processor._use_cuda_kernel = False
    expected = processor.apply(logits.clone(), ctx)

    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(actual[1], logits[1], rtol=0, atol=0)


@pytest.mark.parametrize("placeholder", [-1, 8])
def test_window_penalty_ignores_out_of_vocab_draft(placeholder):
    device = torch.device("cuda")
    history = StagedWriteTensor((1, 32), torch.int32, device, uva_instead_of_gpu=True)
    states = SimpleNamespace(
        device=device,
        max_num_reqs=1,
        all_token_ids=history,
        prompt_len=SimpleNamespace(np=np.array([14])),
    )
    processor = StageWindowPenaltyLogitsProcessor(None, states)
    processor.add_request(0, SimpleNamespace(extra_args={"ace_window": 1, "ace_penalty": 2.0}))
    processor.apply_staged_writes()
    ctx = SimpleNamespace(
        idx_mapping_np=np.array([0]),
        expanded_idx_mapping=torch.zeros(3, device=device, dtype=torch.int32),
        pos=torch.arange(13, 16, device=device),
        expanded_local_pos=torch.arange(3, device=device, dtype=torch.int32),
        input_ids=torch.tensor([4, placeholder, 3], device=device, dtype=torch.int32),
    )
    logits = torch.full((3, 8), 8.0, device=device)
    expected = logits.clone()
    expected[2, 3] = 4.0

    assert processor._use_cuda_kernel
    torch.testing.assert_close(processor.apply(logits.clone(), ctx), expected, rtol=0, atol=0)
    strided_logits = logits.T.contiguous().T
    assert not strided_logits.is_contiguous()
    torch.testing.assert_close(processor.apply(strided_logits, ctx), expected, rtol=0, atol=0)
