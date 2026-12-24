# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for OmniBase and AsyncOmni profiler methods."""

import inspect
from unittest.mock import AsyncMock, Mock

import pytest

from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.omni_base import OmniBase

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_removed_diffusion_batch_size_fails_loudly():
    with pytest.raises(TypeError, match="diffusion_batch_size.*max_num_seqs"):
        OmniBase(model="test-model", diffusion_batch_size=8)


@pytest.mark.parametrize("frontend", [OmniBase, AsyncOmni])
@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("start_profile", ["profile_prefix", "stages", "delay_iterations", "max_iterations", "profiler_kwargs"]),
        ("stop_profile", ["stages"]),
    ],
)
def test_profile_signature(frontend, method, args):
    func = getattr(frontend, method)
    assert inspect.iscoroutinefunction(func) is (frontend is AsyncOmni)
    params = inspect.signature(func).parameters
    assert list(params) == ["self", *args]
    assert all(params[arg].default is None for arg in args)
    assert all(params[arg].kind is inspect.Parameter.KEYWORD_ONLY for arg in args[2:])


@pytest.mark.parametrize(
    ("options", "prefix", "stages", "overrides"),
    [
        ({}, None, None, {}),
        ({"profile_prefix": "trace"}, "trace", None, {}),
        ({"stages": [0, 2]}, None, [0, 2], {}),
        ({"profile_prefix": "workflow", "stages": [1]}, "workflow", [1], {}),
        ({"stages": []}, None, [], {}),
        ({"stages": [0]}, None, [0], {"delay_iterations": 0, "max_iterations": 4, "profiler_kwargs": {}}),
    ],
)
@pytest.mark.asyncio
async def test_profile_workflow(options, prefix, stages, overrides):
    sync_rpc = Mock(return_value=[{"stage_0": "started"}])
    sync = Mock(spec=OmniBase, engine=Mock())
    sync.engine.collective_rpc = sync_rpc
    async_rpc = AsyncMock(return_value=sync_rpc.return_value)
    frontend = Mock(spec=AsyncOmni, collective_rpc=async_rpc)

    assert OmniBase.start_profile(sync, **options, **overrides) is sync_rpc.return_value
    assert await AsyncOmni.start_profile(frontend, **options, **overrides) is async_rpc.return_value
    start = {"method": "profile", "args": (True, prefix), "stage_ids": stages}
    sync_rpc.assert_called_once_with(**start, **({"kwargs": overrides} if overrides else {}))
    async_rpc.assert_awaited_once_with(**start, kwargs=overrides or None)

    sync_rpc.reset_mock()
    async_rpc.reset_mock()
    sync_rpc.return_value = async_rpc.return_value = [{"stage_0": "stopped"}]
    stop_options = {"stages": stages} if "stages" in options else {}
    assert OmniBase.stop_profile(sync, **stop_options) is sync_rpc.return_value
    assert await AsyncOmni.stop_profile(frontend, **stop_options) is async_rpc.return_value
    sync_rpc.assert_called_once_with(method="profile", args=(False, None), stage_ids=stages)
    async_rpc.assert_awaited_once_with(method="profile", args=(False, None), stage_ids=stages)


@pytest.mark.parametrize("options", [{"delay_iterations": -1}, {"max_iterations": -1}])
@pytest.mark.asyncio
async def test_invalid_profile_bounds_fail_before_rpc(options):
    with pytest.raises(ValueError):
        OmniBase.start_profile(Mock(spec=OmniBase), **options)
    with pytest.raises(ValueError):
        await AsyncOmni.start_profile(Mock(spec=AsyncOmni), **options)
