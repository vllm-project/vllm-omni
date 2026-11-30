# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.cosyvoice3.cosyvoice3_code2wav import CosyVoice3Code2Wav

pytestmark = [pytest.mark.core_model, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("finalize", [False, True])
def test_hift_batch_preserves_request_order_and_state(finalize):
    model = object.__new__(CosyVoice3Code2Wav)
    model.flow_model = SimpleNamespace(pre_lookahead_len=0, token_mel_ratio=2)
    items = []
    for row, offset in enumerate([5, 17, 5]):
        items.append(
            dict(
                token=torch.full((1, 4), row),
                prompt_token=torch.zeros(1, 1),
                prompt_feat=torch.zeros(1, 2, 80),
                embedding=torch.zeros(1, 192),
                cache_state={"mel": torch.full((1, 80, 2), row), "mel_offset": offset, "phase_acc": None},
                finalize=finalize,
            )
        )
    calls = []

    def vocode(feat, *, cache_state, finalize):
        calls.append((feat.size(0), cache_state["mel_offset"]))
        torch.testing.assert_close(feat[:, 0, 0].cpu(), cache_state["mel"][:, 0, 0])
        return feat, None if finalize else cache_state

    model._forward_mel = lambda **kw: kw["token"][:, :1].to("cuda").view(-1, 1, 1).expand(-1, 80, 8)
    model._stream_hift_from_feat = vocode
    results = model.forward_streaming_batch(items)
    assert sorted(calls) == [(1, 17), (2, 5)]
    for row, (wave, state) in enumerate(results):
        assert wave.shape == (1, 80, 8)
        assert (wave == row).all()
        if finalize:
            assert state is None
        else:
            assert state["mel_offset"] == items[row]["cache_state"]["mel_offset"]
            torch.testing.assert_close(state["mel"], items[row]["cache_state"]["mel"])
