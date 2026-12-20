# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage output I/O for the native output driver (``OMNI_CONTROL_BACKEND=rust``)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion.data import is_diffusion_request_started_output

logger = init_logger(__name__)


class NativeOutputPort:
    """Orchestrator mixin whose output loop is sequenced by ``_omni_control.OutputDriver``.

    The driver decides every step; each ``_output_*`` method performs one
    stage read, processing step or bookkeeping call on the orchestrator. Stage
    reads and processing steps return a failure as the exception instead of
    raising it, so the driver chooses between recovery, a quiet stop on
    shutdown and re-raising. Routing, finishing and replica recovery call the
    orchestrator's own effect methods directly. In event mode the driver also
    schedules the orchestrator's shared event source: it opens the source,
    plans each reader reconcile from ``_output_survey()``, and after every
    ``_output_wait`` decides between stopping, reconciling, going idle and
    dispatching.
    """

    if TYPE_CHECKING:
        num_stages: int
        stage_pools: Any
        _shutdown_event: asyncio.Event
        _orch_monitor: Any
        _event_driven_orch: bool
        _native_control: Any
        _native_registry: Any
        _output_sequence: int | None
        _superseded: Any
        _absorb_diffusion_metrics: Any
        _process_llm_stage_outputs: Any
        _output_open: Any
        _output_survey: Any
        _output_reconcile: Any
        _output_wait: Any
        _output_close: Any
        _drive_native: Any

    async def _run_native_outputs(self) -> None:
        """Run the native output loop until it ends, then close the event source if it was opened."""
        native = self._native_control
        if native is None:
            raise RuntimeError("The native output loop requires OMNI_CONTROL_BACKEND=rust")
        try:
            await self._drive_native(native.OutputDriver())
        finally:
            await self._output_close()

    def _output_event_driven(self) -> bool:
        return self._event_driven_orch

    def _output_shutdown(self) -> bool:
        return self._shutdown_event.is_set()

    def _output_stage_count(self) -> int:
        return self.num_stages

    def _output_replicas(self, stage_id: int) -> list[int]:
        return self.stage_pools[stage_id].available_replica_ids()

    def _output_is_diffusion(self, stage_id: int) -> bool:
        return self.stage_pools[stage_id].stage_type == "diffusion"

    def _output_is_live(self, stage_id: int, replica_id: int) -> bool:
        return replica_id in self.stage_pools[stage_id].live_replica_ids()

    def _output_engine_dead(self, error: BaseException) -> bool:
        return isinstance(error, EngineDeadError)

    def _output_note_loop(self, idle: bool) -> None:
        self._orch_monitor.note_loop(idle=idle)

    def _output_sleep(self, seconds: float) -> Awaitable[None]:
        return asyncio.sleep(seconds)

    def _output_report(self, stage_id: int, replica_id: int, error: BaseException, reader: bool) -> None:
        if reader:
            logger.error("[Orchestrator] Stage-%s replica-%s reader failed: %r", stage_id, replica_id, error)
        else:
            logger.error("[Orchestrator] Stage-%s replica-%s processing failed", stage_id, replica_id, exc_info=error)

    def _output_poll_diffusion(self, stage_id: int, replica_id: int) -> Any:
        try:
            self._output_sequence = self._native_registry.sequence()
            return self.stage_pools[stage_id].poll_diffusion_output(replica_id)
        except Exception as exc:
            return exc

    def _output_absorb(self, stage_id: int, replica_id: int, output: Any) -> bool | Exception:
        try:
            return self._absorb_diffusion_metrics(stage_id, replica_id, output) or self._superseded(
                getattr(output, "request_id", None)
            )
        except Exception as exc:
            return exc

    def _output_started(self, output: Any) -> bool | Exception:
        try:
            return is_diffusion_request_started_output(output)
        except Exception as exc:
            return exc

    async def _output_poll_llm(self, stage_id: int, replica_id: int, timeout_s: float) -> Any:
        try:
            batch = await self.stage_pools[stage_id].poll_llm_raw_output(replica_id, timeout_s=timeout_s)
            self._output_sequence = self._native_registry.sequence()
            return batch
        except Exception as exc:
            return exc

    async def _output_process_diffusion(self, stage_id: int, output: Any) -> Any:
        pool = self.stage_pools[stage_id]
        try:
            output = await pool.process_diffusion_output(output)
            if output is not None:
                pool.record_output_timestamps([output])
        except Exception as exc:
            return exc
        return output

    async def _output_process_llm(
        self, stage_id: int, replica_id: int, raw_outputs: Any
    ) -> tuple[list[Any], set[str]] | Exception:
        raw_terminal_request_ids: set[str] = set()
        try:
            processed = await self._process_llm_stage_outputs(
                stage_id, replica_id, raw_outputs, raw_terminal_request_ids
            )
        except Exception as exc:
            return exc
        return processed, raw_terminal_request_ids
