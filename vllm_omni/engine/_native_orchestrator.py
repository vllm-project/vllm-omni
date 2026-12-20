# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Asyncio ports for the native scheduler. Only loaded by the opt-in backend."""

import asyncio

from vllm_omni.engine._native_outputs import NativeOutputPort
from vllm_omni.engine._native_requests import NativeRequestPort
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorBase


class NativeScheduler(NativeRequestPort, NativeOutputPort, OrchestratorBase):
    """Keep the host's task group and cancellation scope around both Rust lanes."""

    async def run(self) -> None:
        try:
            await self._serve()
        finally:
            try:
                for state in self._native_registry.values():
                    self._finish_request_state(state, "error", "engine_shutdown")
            finally:
                self._native_registry.clear()

    async def _orchestration_output_handler(self) -> None:
        try:
            await self._run_native_outputs()
        except asyncio.CancelledError:
            return


class RustOrchestrator(NativeScheduler, Orchestrator):
    """Turn-mode I/O surface for the Rust scheduler."""
