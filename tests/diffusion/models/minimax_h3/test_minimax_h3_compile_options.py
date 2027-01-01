# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("platform", ["rocm", "cuda", "cpu"])
def test_dit_preserves_explicit_bf16_casts(monkeypatch, platform):
    device = SimpleNamespace(is_rocm=lambda: platform == "rocm", is_cuda=lambda: platform == "cuda")
    monkeypatch.setattr(minimax_h3_transformer, "current_omni_platform", device)
    model = object.__new__(minimax_h3_transformer.MiniMaxH3DiTModel)

    expected = {} if platform == "cpu" else {"emulate_precision_casts": True}
    assert model.inductor_compile_options == expected
