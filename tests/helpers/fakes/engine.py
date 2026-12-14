# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reusable engine placeholders for tests."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any


class RealtimeEngineClient:
    """Record generate kwargs and yield one configured result."""

    def __init__(self, policy_server_config: dict[str, Any], result: object) -> None:
        self.policy_server_config = policy_server_config
        self.result = result
        self.generate_kwargs: dict[str, Any] | None = None

    def get_diffusion_od_config(self) -> SimpleNamespace:
        return SimpleNamespace(model_config={"policy_server_config": self.policy_server_config})

    async def generate(self, **kwargs: Any) -> AsyncIterator[object]:
        self.generate_kwargs = kwargs
        yield self.result


def make_realtime_engine_client(
    policy_server_config: dict[str, Any],
    result: object,
) -> RealtimeEngineClient:
    """Create an engine client fake for realtime serving tests."""
    return RealtimeEngineClient(policy_server_config, result)
