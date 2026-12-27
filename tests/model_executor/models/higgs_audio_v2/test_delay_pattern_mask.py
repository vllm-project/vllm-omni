# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.platforms import current_platform

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.higgs_audio_v2.delay_pattern_mask import mask_audio_logits_

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA mask kernel"),
]


_cuda_cases = pytest.mark.parametrize(
    "_gpu",
    [
        pytest.param("L4", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1)),
        pytest.param("H100", marks=hardware_marks(res={"cuda": ["H100", "B200"]}, num_cards=1)),
    ],
)


def _reference(logits, states, bos, eos):
    """The original per-codebook masking, executed on CPU for comparison."""
    for i, (delay, remaining) in enumerate(states):
        for q in range(logits.shape[1]):
            forced = None
            if remaining >= 0 and q < logits.shape[1] - remaining:
                forced = eos
            elif remaining < 0 and q > delay:
                forced = bos
            if forced is not None:
                keep = logits[i, q, forced].clone()
                logits[i, q].fill_(float("-inf"))
                logits[i, q, forced] = keep
            else:
                logits[i, q, bos] = float("-inf")
                if remaining >= 0 or q != 0:
                    logits[i, q, eos] = float("-inf")
    return logits


@pytest.mark.parametrize("q,v", [(2, 8), (8, 1026)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("strided", [False, True])
@_cuda_cases
def test_delay_mask_matches_original(_gpu, q, v, dtype, strided):
    states = [(delay, remaining) for delay in range(q) for remaining in range(-1, q + 1)]
    raw = torch.randn((len(states), q, v * (2 if strided else 1)), dtype=dtype, device="cuda")
    logits = raw[..., ::2] if strided else raw
    logits[0, 0, 0] = float("nan")
    logits[0, 0, 1] = float("inf")
    expected = _reference(logits.cpu(), states, v - 2, v - 1)
    padding = raw[..., 1::2].cpu() if strided else None
    pointer = logits.data_ptr()
    mask_audio_logits_(logits, states, v - 2, v - 1)
    assert logits.data_ptr() == pointer
    torch.testing.assert_close(logits.cpu(), expected, atol=0, rtol=0, equal_nan=True)
    if padding is not None:
        torch.testing.assert_close(raw[..., 1::2].cpu(), padding, atol=0, rtol=0)


@_cuda_cases
def test_empty_audio_batch(_gpu):
    logits = torch.empty((0, 8, 1026), device="cuda", dtype=torch.bfloat16)
    mask_audio_logits_(logits, [], 1024, 1025)
    assert logits.shape == (0, 8, 1026)


@pytest.mark.parametrize("q", [2, 5, 8])
@_cuda_cases
def test_delay_update_matches_host(_gpu, q):
    from vllm_omni.model_executor.models.higgs_audio_v2.delay_pattern_mask import advance_delay_

    bos, eos = 30, 31
    states = [(d, r) for d in range(q) for r in range(-1, q) if r != 0]
    cases = [(d, r, pos) for d, r in states for pos in range(-1, q)]
    original = torch.arange(q).repeat(len(cases), 1)
    expected = original.clone()
    updated = []
    for i, (d, r, pos) in enumerate(cases):
        if pos >= 0:
            original[i, pos] = eos
        expected[i] = original[i]
        expected[i, d + 1 :] = bos
        if r >= 0:
            expected[i, : q - r] = eos
            r -= 1
        elif 0 <= pos <= d:
            expected[i, : pos + 1] = eos
            r = q - 1 - pos
        updated.append([min(d + 1, q - 1), r])
    codes = original.to("cuda", copy=True)
    counters = torch.tensor([[d, r] for d, r, _ in cases], device="cuda", dtype=torch.int32)
    before = counters.clone()
    actual = advance_delay_(codes, counters, bos, eos)
    assert torch.equal(codes.cpu(), expected)
    assert actual.tolist() == updated
    assert torch.equal(counters, before)


@_cuda_cases
def test_device_history_matches_reordered_host_rows(_gpu):
    from vllm_omni.model_executor.models.higgs_audio_v2.configuration_higgs_audio_v2 import HiggsAudioV2Config
    from vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_v2_talker import (
        HiggsAudioV2TalkerForConditionalGeneration,
    )

    host, device = (object.__new__(HiggsAudioV2TalkerForConditionalGeneration) for _ in range(2))
    for model in (host, device):
        model.config = HiggsAudioV2Config()
        model._audio_state = {}
    bos, eos = host.config.audio_stream_bos_id, host.config.audio_stream_eos_id
    for step in range(20):
        if step == 10:
            for model in (host, device):
                model.on_requests_finished(["b", "b"])
                assert "b" not in model._audio_state
            assert device._device_delays(["b"], device._audio_state["a"]["device_delay"].device).tolist() == [[0, -1]]
        keys = ["a", "b"] if step < 9 else ["a", "new", "b"]
        if step % 2:
            keys.reverse()
        codes = torch.ones((len(keys), 8), dtype=torch.long, device="cuda")
        if step == 12:
            codes[keys.index("a"), 0] = eos
        logits = torch.zeros((len(keys), 8, 1026), device=codes.device)
        delays = device._device_delays(keys, codes.device)
        mask_audio_logits_(logits, delays, bos, eos)
        torch.manual_seed(100 + step)
        expected = host._advance_host_audio(codes.clone(), logits, list(range(len(keys))), keys, None)
        after_host = torch.rand(4, device=codes.device)
        torch.manual_seed(100 + step)
        device._advance_device_audio(keys, delays, codes, logits)
        assert torch.equal(after_host, torch.rand(4, device=codes.device))
        assert torch.equal(codes, expected)
        for key in keys:
            ref = host._audio_state[key]
            state = device._audio_state[key]
            assert not {"num_delay", "num_remaining_delays", "should_terminate"}.intersection(state)
            assert torch.equal(state["audio_out_ids"], ref["audio_out_ids"][:, -7:])
            delay, remaining = state["device_delay"].tolist()
            if ref["should_terminate"]:
                assert remaining == 0
            else:
                assert delay == ref["num_delay"]
                assert remaining == (ref["num_remaining_delays"] or -1)
    for model in (host, device):
        model.on_requests_finished(["a", "new"])
        assert set(model._audio_state) == {"b"}
