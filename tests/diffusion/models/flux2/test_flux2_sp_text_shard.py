# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""FLUX.2 shards the text tokens across SP ranks only when the text splits evenly and the image is not padded."""

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _set_forward_context(monkeypatch, flux2, sp_padding_size):
    ctx = SimpleNamespace(split_text_embed_in_sp=None, sp_padding_size=sp_padding_size)
    monkeypatch.setattr(flux2, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(flux2, "get_forward_context", lambda: ctx)
    return ctx


@pytest.mark.parametrize(
    ("num_txt_tokens", "sp_size", "sp_padding_size", "expected"),
    [(512, 8, 0, True), (512, 4, 0, True), (510, 8, 0, False), (512, 8, 16, False)],
)
def test_text_is_sharded_when_it_splits_evenly_and_the_image_is_not_padded(
    monkeypatch, num_txt_tokens, sp_size, sp_padding_size, expected
):
    from vllm_omni.diffusion.models.flux2 import flux2_transformer as flux2

    ctx = _set_forward_context(monkeypatch, flux2, sp_padding_size)

    assert flux2._split_text_embed_in_sp(num_txt_tokens, sp_size) is expected
    assert ctx.split_text_embed_in_sp is expected


@pytest.mark.parametrize("sp_size", [None, 1])
def test_text_stays_replicated_without_sequence_parallelism(monkeypatch, sp_size):
    from vllm_omni.diffusion.models.flux2 import flux2_transformer as flux2

    ctx = _set_forward_context(monkeypatch, flux2, 0)

    assert flux2._split_text_embed_in_sp(512, sp_size) is False
    assert ctx.split_text_embed_in_sp is None


def test_text_stays_replicated_without_a_forward_context(monkeypatch):
    from vllm_omni.diffusion.models.flux2 import flux2_transformer as flux2

    monkeypatch.setattr(flux2, "is_forward_context_available", lambda: False)

    assert flux2._split_text_embed_in_sp(512, 8) is False
