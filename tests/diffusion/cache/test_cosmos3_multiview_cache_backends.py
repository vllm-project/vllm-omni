# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos3 multiview opts into SeaCache per backend, like single-view Cosmos3."""

import pytest

from vllm_omni.diffusion.cache.cachedit.backend import CUSTOM_DIT_ENABLERS
from vllm_omni.diffusion.cache.seacache.backend import CUSTOM_SEACACHE_ENABLERS
from vllm_omni.diffusion.cache.selector import get_cache_backend
from vllm_omni.diffusion.cache.teacache.backend import CUSTOM_TEACACHE_ENABLERS
from vllm_omni.diffusion.registry import _NO_CACHE_ACCELERATION


class Cosmos3MultiviewPipeline:
    """Stand-in carrying only the class name the backends dispatch on."""

    transformer = None


def test_multiview_is_not_globally_opted_out():
    assert "Cosmos3MultiviewPipeline" not in _NO_CACHE_ACCELERATION


def test_multiview_has_a_seacache_enabler():
    assert "Cosmos3MultiviewPipeline" in CUSTOM_SEACACHE_ENABLERS


@pytest.mark.parametrize(
    ("backend", "message"),
    [
        ("cache_dit", "Cache-DiT is not validated for Cosmos3MultiviewPipeline"),
        ("tea_cache", "TeaCache is not validated for Cosmos3MultiviewPipeline"),
    ],
)
def test_unvalidated_backends_refuse_multiview(backend, message):
    cache = get_cache_backend(backend, {})
    with pytest.raises(ValueError, match=message):
        cache.enable(Cosmos3MultiviewPipeline())


@pytest.mark.parametrize("pipeline", ["Cosmos3OmniDiffusersPipeline", "Cosmos3OmniPipeline"])
def test_single_view_cosmos3_routing_is_unchanged(pipeline):
    assert pipeline not in _NO_CACHE_ACCELERATION
    assert CUSTOM_DIT_ENABLERS[pipeline].__name__ == "enable_cache_for_cosmos3"
    assert CUSTOM_SEACACHE_ENABLERS[pipeline].__name__ == "enable_cosmos3_seacache"
    assert pipeline not in CUSTOM_TEACACHE_ENABLERS
