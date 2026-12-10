# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Distinct Q/K/V and VAE construction protect the FIA integration contract."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from tests.diffusion.models.minimax_h3.test_minimax_h3_vae_npu_fia import _FakeDecoder, _NPUTensor
from vllm_omni.diffusion.models.minimax_h3 import vae, vae_npu_fia

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_fia_forwards_distinct_qkv_and_restores_operator_output(monkeypatch):
    tensors = [torch.arange(24, dtype=torch.float16).reshape(1, 2, 3, 4) + offset for offset in (0, 100, 200)]
    raw_output = tensors[2].transpose(1, 2) + 7
    operator = Mock(return_value=(raw_output, None))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=operator))
    device = Mock(spec=torch.device, type="npu")
    decoder = _FakeDecoder()
    vae_npu_fia.install_vae_npu_fia(decoder, device, Mock(), enabled=True)

    result = decoder.transformer_blocks[0].attn.perform_attention(*[_NPUTensor(t, device) for t in tensors], {})

    for actual, expected in zip(operator.call_args.args, tensors):
        assert actual.is_contiguous()
        assert torch.equal(actual, expected.transpose(1, 2))
    assert torch.equal(result, tensors[2] + 7)


@pytest.mark.parametrize("enabled", [False, True])
def test_video_vae_installs_fia_before_constructing_residency_stagers(monkeypatch, enabled):
    class Remote(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.decoder = _FakeDecoder()

    monkeypatch.setattr(vae, "_load_component_config", lambda _: {})
    monkeypatch.setattr(vae, "_load_remote_component", lambda *args, **kwargs: Remote())
    monkeypatch.setattr(vae, "install_h3_vae_optimizations", Mock())
    monkeypatch.setattr(vae, "install_temporal_stream_patches", Mock())
    captured: list[dict[str, int] | None] = []
    monkeypatch.setattr(
        vae.MiniMaxH3VideoVAE,
        "_build_residency_stagers",
        lambda self, device: captured.append(getattr(self.model.decoder, "_h3_npu_fia_stats", None)),
    )
    device = Mock(spec=torch.device, type="npu")

    adapter = vae.MiniMaxH3VideoVAE(
        "unused", device=device, load_device=torch.device("cpu"), use_fused_infer_attention=enabled
    )

    assert captured == [{"calls": 0, "fallbacks": 0} if enabled else None]
    assert all(
        hasattr(block.attn, "_h3_decoder_fused_infer_attention") is enabled
        for block in adapter.model.decoder.transformer_blocks
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_lightvae_on_npu_skips_native_optimizations_and_honors_fia_gate(monkeypatch, enabled):
    from vllm_omni.diffusion.models.minimax_h3 import lightvae

    class Remote(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.decoder = _FakeDecoder()

    monkeypatch.setattr(lightvae, "read_h3_lite_decoder_checkpoint", lambda _: SimpleNamespace(kept_layers=[]))
    monkeypatch.setattr(lightvae, "install_h3_lite_decoder", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae, "_load_component_config", lambda _: {})
    monkeypatch.setattr(vae, "_load_remote_component", lambda *args, **kwargs: Remote())
    optimize = Mock()
    monkeypatch.setattr(vae, "install_h3_vae_optimizations", optimize)
    monkeypatch.setattr(vae, "install_temporal_stream_patches", Mock())
    monkeypatch.setattr(vae.MiniMaxH3VideoVAE, "_build_residency_stagers", lambda self, device: None)
    device = Mock(spec=torch.device, type="npu")

    adapter = vae.MiniMaxH3VideoVAE(
        "unused",
        device=device,
        load_device=torch.device("cpu"),
        lightvae_decoder_path="lite.safetensors",
        use_fused_infer_attention=enabled,
    )

    optimize.assert_not_called()
    stats = getattr(adapter.model.decoder, "_h3_npu_fia_stats", None)
    assert stats == ({"calls": 0, "fallbacks": 0} if enabled else None)
    assert all(
        hasattr(block.attn, "_h3_decoder_fused_infer_attention") is enabled
        for block in adapter.model.decoder.transformer_blocks
    )
