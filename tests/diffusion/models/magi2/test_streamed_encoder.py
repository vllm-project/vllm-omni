# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from itertools import chain
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.models.magi2.streamed_encoder import StreamedTextEncoder
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.register_buffer("scale", torch.tensor(0.5), persistent=False)
        self.fail = False

    def forward(self, hidden):
        if self.fail:
            raise RuntimeError("decoder failed")
        return self.proj(hidden) * self.scale


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Linear(4, 4)
        self.model.language_model = language = nn.Module()
        language.embed_tokens = nn.Embedding(8, 4)
        language.layers = nn.ModuleList(_Decoder() for _ in range(3))
        language.norm = nn.LayerNorm(4)
        language.rotary_emb = nn.Module()
        language.rotary_emb.register_buffer("inv_freq", torch.arange(4), persistent=False)

    def forward(self, tokens):
        language = self.model.language_model
        hidden = self.model.visual(language.embed_tokens(tokens)) + language.rotary_emb.inv_freq
        for layer in language.layers:
            hidden = layer(hidden)
        return language.norm(hidden)


@pytest.fixture
def encoder(monkeypatch):
    patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
    return _Encoder().eval().requires_grad_(False)


def _bytes(module):
    return sum(t.nbytes for t in chain(module.parameters(), module.buffers()))


@torch.inference_mode()
def test_streamed_encoder_stages_once_and_reuses_masters(encoder):
    tokens = torch.tensor([0, 1, 2])
    expected = encoder(tokens)
    total_bytes = _bytes(encoder)
    layers = encoder.model.language_model.layers
    layer_bytes = _bytes(layers)
    parameters = tuple(encoder.parameters())
    staged = StreamedTextEncoder(encoder, "cpu", pin_memory=False)
    assert staged.module is encoder
    assert staged.to("meta") is staged
    assert _bytes(layers) == 0
    assert sum(group.master.nbytes for group in staged._stager._groups) == total_bytes - layer_bytes
    assert (
        sum(t.nbytes for h in staged._omni_layerwise_hooks for t in h.dtype_cpu_flattened_weights.values())
        == layer_bytes
    )

    captured = []
    handle = layers[-1].register_forward_hook(lambda _module, _args, output: captured.append(output))
    try:
        for _ in range(2):
            staged.load_to_device()
            staged.load_to_device()
            assert _bytes(layers) == 0
            torch.testing.assert_close(staged.module(tokens), expected)
            torch.testing.assert_close(staged(tokens=tokens), expected)
            assert _bytes(layers) == _bytes(layers[0]) > 0
            staged.offload_to_cpu()
            staged.offload_to_cpu()
            assert _bytes(layers) == 0
            assert not staged._stager.loaded
    finally:
        handle.remove()
    assert len(captured) == 4
    assert all(a is b for a, b in zip(parameters, encoder.parameters(), strict=True))


@torch.inference_mode()
def test_failed_prompt_releases_current_and_prefetched_layers(encoder):
    tokens = torch.tensor([3, 4])
    expected = encoder(tokens)
    layers = encoder.model.language_model.layers
    staged = StreamedTextEncoder(encoder, torch.device("cpu"), pin_memory=False)
    layers[1].fail = True
    staged.load_to_device()
    with pytest.raises(RuntimeError, match="decoder failed"):
        staged(tokens)
    assert _bytes(layers[1]) > 0 and _bytes(layers[2]) > 0
    staged.offload_to_cpu()
    assert _bytes(layers) == 0
    assert not staged._stager.loaded

    layers[1].fail = False
    staged.load_to_device()
    torch.testing.assert_close(staged(tokens), expected)
    staged.offload_to_cpu()


@torch.inference_mode()
def test_checkpoint_backed_layers_restore_original_storage(encoder):
    tokens = torch.tensor([0, 2, 3])
    expected = encoder(tokens)
    layers = encoder.model.language_model.layers
    original = [t.data_ptr() for t in chain(layers.parameters(), layers.buffers())]
    with patch.object(current_omni_platform, "Stream", wraps=current_omni_platform.Stream) as streams:
        staged = StreamedTextEncoder(encoder, "cpu", pin_memory=False, keep_checkpoint_views=True)
        streams.assert_called_once()
    assert not hasattr(staged, "_omni_layerwise_hooks")
    for fail in (False, True, False):
        layers[1].fail = fail
        staged.load_to_device()
        if fail:
            with pytest.raises(RuntimeError, match="decoder failed"):
                staged(tokens)
        else:
            torch.testing.assert_close(staged(tokens), expected)
        assert [t.data_ptr() for t in chain(layers.parameters(), layers.buffers())] == original
        staged.offload_to_cpu()
        assert not staged._stager.loaded
