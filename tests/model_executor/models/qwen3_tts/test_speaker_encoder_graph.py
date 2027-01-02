# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.common.ecapa_tdnn import ECAPATimeDelayNet
from vllm_omni.model_executor.models.qwen3_tts.reference_encoder_graph import CapturedBucket
from vllm_omni.model_executor.models.qwen3_tts.speaker_encoder_graph import (
    ECAPASpeakerGraphRunner,
    collect_nonzero_pads,
    encode_ecapa_bucketed,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def small_ecapa() -> ECAPATimeDelayNet:
    cfg = SimpleNamespace(
        mel_dim=16,
        enc_dim=32,
        enc_channels=[32, 32, 32, 32, 96],
        enc_kernel_sizes=[5, 3, 3, 3, 1],
        enc_dilations=[1, 2, 3, 4, 1],
        enc_attention_channels=16,
        enc_res2net_scale=8,
        enc_se_channels=16,
    )
    return ECAPATimeDelayNet(cfg).eval()


def test_bucketed_ecapa_exact_boundaries_and_tail_isolation():
    torch.manual_seed(0)
    net = small_ecapa().to(torch.bfloat16)
    params_before = [p.clone() for p in net.parameters()]
    pads = collect_nonzero_pads(net)
    assert pads == (2, 3, 4)

    for length, width in ((5, 32), (19, 32), (32, 32), (47, 64)):
        mel = torch.randn(1, length, 16, dtype=torch.bfloat16)
        padded = torch.full((1, width, 16), float("nan"), dtype=torch.bfloat16)
        padded[:, :length, :] = mel
        with torch.inference_mode():
            ref = net(mel)
            got = encode_ecapa_bucketed(net, padded, torch.tensor(length, dtype=torch.long), pads)
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, ref, atol=0.1, rtol=0.1)

    for before, after in zip(params_before, net.parameters(), strict=True):
        assert torch.equal(before, after)


def test_runner_fallbacks_short_input_rocm_and_param_reallocation(monkeypatch):
    net = small_ecapa().to(torch.bfloat16)
    runner = ECAPASpeakerGraphRunner(net, device=torch.device("cpu"), dtype=torch.bfloat16, mel_dim=16, buckets=(32,))
    runner.capture()
    assert runner.maybe_encode(torch.randn(1, 20, 16, dtype=torch.bfloat16)) is None

    class FakeGraph:
        def replay(self):
            pass

    runner.param_ptrs = tuple(p.data_ptr() for p in runner.params)
    runner.captured[32] = CapturedBucket(
        graph=FakeGraph(),
        static_in=torch.zeros(1, 32, 16, dtype=torch.bfloat16),
        static_len=torch.tensor(32, dtype=torch.long),
        static_out=torch.ones(1, 32, dtype=torch.bfloat16),
    )

    with torch.inference_mode():
        for short_len in (1, 2, 3, 4):
            assert runner.maybe_encode(torch.randn(1, short_len, 16, dtype=torch.bfloat16)) is None
        o1 = runner.maybe_encode(torch.randn(1, 5, 16, dtype=torch.bfloat16))
        assert o1 is not None
        o1.fill_(99.0)
        o2 = runner.maybe_encode(torch.randn(1, 20, 16, dtype=torch.bfloat16))
        assert o2 is not None and float(o2[0, 0]) == 1.0
        assert runner.maybe_encode(torch.randn(1, 40, 16, dtype=torch.bfloat16)) is None
        pinned = next(net.parameters()).detach()
        net.to(dtype=torch.float32)
        net.to(dtype=torch.bfloat16)
        assert pinned.data_ptr() != next(net.parameters()).data_ptr()
        assert runner.maybe_encode(torch.randn(1, 20, 16, dtype=torch.bfloat16)) is None

    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    rocm_runner = ECAPASpeakerGraphRunner(net, device=torch.device("cuda:0"), dtype=torch.bfloat16, mel_dim=16)
    rocm_runner.device = torch.device("cuda:0")
    rocm_runner.capture()
    assert len(rocm_runner.captured) == 0
