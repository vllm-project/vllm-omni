# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Preserve request errors while releasing idle cache after manual offload."""

from unittest.mock import Mock

import pytest
from torch import nn

from tests.diffusion.models.minimax_h3.test_minimax_h3_dlo_lifecycle import _legacy_distributed_offload_config
from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline, pipeline_minimax_h3

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_request_failure_releases_cache_without_replacing_original_error(monkeypatch, bounded, cleanup_fails):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.od_config = _legacy_distributed_offload_config()
    pipeline._model_cpu_offload_modules = []
    component = Mock()
    release = Mock(side_effect=RuntimeError("purge failed") if cleanup_fails else None)
    if bounded:
        pipeline._dlo_component_cache = Mock(release_if_needed=release)
    else:
        monkeypatch.setattr(pipeline_minimax_h3.current_omni_platform, "empty_cache", release)
    original_error = RuntimeError("decode failed")

    with pytest.raises(RuntimeError) as caught:
        with pipeline._component_on_device(component):
            raise original_error

    assert caught.value is original_error
    component.offload_to_cpu.assert_called_once_with()
    release.assert_called_once_with(**({"force": True} if bounded else {}))
