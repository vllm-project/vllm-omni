# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from tests.model_executor.models.cosyvoice3.test_cosyvoice3_incremental_hift import _make_hift, _make_model
from vllm_omni.model_executor.models.cosyvoice3.cosyvoice3_code2wav import CosyVoice3Code2Wav
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.skipif(not current_omni_platform.is_cuda() or not torch.cuda.is_available(), reason="requires CUDA"),
]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("finalize", [False, True])
@pytest.mark.parametrize("is_nvidia", [False, True])
def test_hift_batch_preserves_request_order_and_state(finalize, is_nvidia, monkeypatch):
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: is_nvidia)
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
    if is_nvidia:
        assert sorted(calls) == [(1, 17), (2, 5)]
    else:
        assert calls == [(1, 5), (1, 17), (1, 5)]
    for row, (wave, state) in enumerate(results):
        assert wave.shape == (1, 80, 8)
        assert (wave == row).all()
        if finalize:
            assert state is None
        else:
            assert state["mel_offset"] == items[row]["cache_state"]["mel_offset"]
            torch.testing.assert_close(state["mel"], items[row]["cache_state"]["mel"])


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_real_hift_batch_carries_each_stream_phase_through_finalize(monkeypatch):
    model = _make_model(_make_hift().cuda(), window_len=32)
    model.flow_model = SimpleNamespace(pre_lookahead_len=0, token_mel_ratio=2)
    mel = torch.randn(2, 80, 144, generator=torch.Generator().manual_seed(17)).cuda()

    def forward_mel(*, token, **kwargs):
        return mel[token[:, 0], :, : 2 * token.shape[1]]

    monkeypatch.setattr(model, "_forward_mel", forward_mel)
    decode = model._stream_hift_from_feat
    batch_sizes = []

    def observe_decode(feat, **kwargs):
        batch_sizes.append(feat.size(0))
        return decode(feat, **kwargs)

    monkeypatch.setattr(model, "_stream_hift_from_feat", observe_decode)
    batch_states = [None, None]
    single_states = [None, None]
    saw_distinct_phases = False
    begin = 0
    for step, end in enumerate((16, 32, 48, 64, 72)):
        finalize = end == 72
        order = (1, 0) if step % 2 else (0, 1)
        items = [
            dict(
                token=torch.full((1, end), stream),
                prompt_token=torch.zeros(1, 1),
                prompt_feat=torch.zeros(1, 2, 80),
                embedding=torch.zeros(1, 192),
                token_offset_tokens=begin,
                cache_state=batch_states[stream],
                finalize=finalize,
            )
            for stream in order
        ]
        batch_sizes.clear()
        results = model.forward_streaming_batch(items)
        assert batch_sizes == [2]
        for stream, (wave, state) in zip(order, results, strict=True):
            expected_wave, expected_state = decode(
                mel[stream : stream + 1, :, 2 * begin : 2 * end],
                cache_state=single_states[stream],
                finalize=finalize,
            )
            assert wave.shape == expected_wave.shape and wave.numel() > 0
            torch.testing.assert_close(wave, expected_wave, atol=1e-4, rtol=1e-4)
            if finalize:
                assert state is None and expected_state is None
            else:
                assert state["mel_offset"] == expected_state["mel_offset"]
                torch.testing.assert_close(state["phase_acc"], expected_state["phase_acc"], atol=1e-4, rtol=0)
            single_states[stream] = expected_state
            batch_states[stream] = state
        if not finalize and single_states[0]["phase_acc"] is not None:
            saw_distinct_phases |= not torch.allclose(
                single_states[0]["phase_acc"], single_states[1]["phase_acc"], atol=1e-4, rtol=0
            )
        begin = end
    assert saw_distinct_phases
