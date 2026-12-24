# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(("is_rocm", "expected"), [(True, {"emulate_precision_casts": True}), (False, {})])
def test_dit_emulates_precision_casts_only_on_rocm(monkeypatch, is_rocm, expected):
    monkeypatch.setattr(minimax_h3_transformer, "current_omni_platform", SimpleNamespace(is_rocm=lambda: is_rocm))
    model = object.__new__(minimax_h3_transformer.MiniMaxH3DiTModel)

    assert model.inductor_compile_options == expected
