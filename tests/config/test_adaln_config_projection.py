# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Typed diffusion config must preserve explicit AdaLN cache options."""

from multiprocessing.reduction import ForkingPickler
from unittest.mock import Mock

import pytest

from vllm_omni.config.omni_config import _DiffusionConfigProjection
from vllm_omni.diffusion.data import OmniDiffusionConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("enabled", [False, True])
def test_adaln_options_survive_typed_projection_pickle_and_runtime(enabled, monkeypatch):
    projection = _DiffusionConfigProjection.from_kwargs(
        enable_layerwise_offload=True,
        enable_adaln_cache=enabled,
        adaln_cache_max_gib=1.25,
        adaln_cache_reserve_gib=0.5,
    )
    restored = ForkingPickler.loads(ForkingPickler.dumps(projection))
    monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda _self: 29500)
    enrich = Mock()
    monkeypatch.setattr(OmniDiffusionConfig, "enrich_config", enrich)
    restored.enrich_config()
    enrich.assert_called_once()
    assert restored.enable_adaln_cache is enabled
    assert restored.adaln_cache_max_gib == 1.25
    assert restored.adaln_cache_reserve_gib == 0.5


@pytest.mark.parametrize("budget", [0, 1, 1.25])
def test_adaln_projection_accepts_integer_and_float_budgets(budget):
    projection = _DiffusionConfigProjection.from_kwargs(adaln_cache_max_gib=budget)
    assert projection.adaln_cache_max_gib == budget


@pytest.mark.parametrize(
    "options",
    [
        {"enable_adaln_cache": "false"},
        {"adaln_cache_max_gib": True},
        {"adaln_cache_max_gib": -1},
        {"adaln_cache_max_gib": float("nan")},
        {"adaln_cache_reserve_gib": float("inf")},
    ],
)
def test_adaln_projection_rejects_invalid_option_types_and_budgets(options):
    with pytest.raises((TypeError, ValueError)):
        _DiffusionConfigProjection.from_kwargs(**options)
