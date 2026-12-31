# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Direct workers validate configured deployment IDs before topology exchange."""

import re

import pytest

from tests.diffusion.weight_management.fakes import make_startup_context
from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_local_deployment_id_is_unscoped_and_configured_id_is_preserved():
    ctx = make_startup_context()
    manager = HostWeightManagerImpl(ctx)
    value, scoped = manager.deployment_id()
    assert re.fullmatch("[0-9a-f]{32}", value) and not scoped
    ctx.od_config.deployment_id = "a" * 32
    assert manager.deployment_id() == ("a" * 32, True)


@pytest.mark.parametrize("value", ["", "A" * 32, "a" * 31, "a" * 33, 123])
def test_invalid_deployment_id_fails_at_boundary(value):
    ctx = make_startup_context()
    ctx.od_config.deployment_id = value
    with pytest.raises(ConfigError, match="deployment_id"):
        HostWeightManagerImpl(ctx).deployment_id()
