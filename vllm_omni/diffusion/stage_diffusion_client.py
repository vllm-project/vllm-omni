# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Stage Diffusion Client for vLLM-Omni multi-stage runtime.

Owns the frontend-side ZMQ sockets for StageDiffusionProc and exposes the
interface the Orchestrator expects from a stage client.
"""

from __future__ import annotations

import asyncio
import multiprocessing.connection
import time
import uuid
import weakref
from dataclasses import fields, is_dataclass
from threading import Thread
from typing import TYPE_CHECKING, Any

import zmq
import zmq.asyncio
from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion.stage_diffusion_proc import (
    StageDiffusionProc,
    StageDiffusionProcManager,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import (
    OmniMsgpackDecoder,
    OmniMsgpackEncoder,
)
from vllm_omni.engine.stage_client import StageClientBase
from vllm_omni.engine.stage_init_utils import StageMetadata
from vllm_omni.metrics.utils import DIFFUSION_METRICS_ONLY_REQUEST_ID
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.platforms import current_omni_platform
from vllm_omni.request_capabilities import RuntimeServingMetadata

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniInteractionPrompt, OmniPromptType

logger = init_logger(__name__)

_MISSING_RPC_RESULT = object()


def create_diffusion_client(
    model: str,
    od_config: OmniDiffusionConfig,
    metadata: StageMetadata,
    stage_init_timeout: int,
    use_inline: bool = False,
) -> Any:
    """Factory to create either an inline or out-of-process diffusion client."""
    if use_inline:
        from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient

        return InlineStageDiffusionClient(model, od_config, metadata)
    proc_manager = StageDiffusionProcManager(
        model=model,
        od_config=od_config,
        stage_init_timeout=stage_init_timeout,
    )
    return StageDiffusionClient.from_addresses(
        metadata,
        request_address=proc_manager.addresses.inputs[0],
        response_address=proc_manager.addresses.outputs[0],
        proc_manager=proc_manager,
    )


class StageDiffusionClient(StageClientBase):
    """Communicates with StageDiffusionProc via ZMQ for use inside the Orchestrator.

    Exposes the same attributes and async methods the Orchestrator
    uses on StageEngineCoreClient, but routes execution through
    a StageDiffusionProc subprocess instead of running the diffusion
    engine in-process.
    """

    stage_type: str = "diffusion"
    replica_id: int = 0
    is_comprehension: bool = False

    def __init__(
        self,
        metadata: StageMetadata,
        request_address: str,
        response_address: str,
        *,
        proc_manager: StageDiffusionProcManager | None = None,
        serving_metadata: RuntimeServingMetadata | None = None,
    ) -> None:
        self._initialize_client(
            metadata,
            request_address,
            response_address,
            proc_manager=proc_manager,
            serving_metadata=serving_metadata,
        )

    @classmethod
    def from_addresses(
        cls,
        metadata: StageMetadata,
        request_address: str,
        response_address: str,
        *,
        proc_manager: StageDiffusionProcManager | None = None,
        serving_metadata: RuntimeServingMetadata | None = None,
    ) -> StageDiffusionClient:
        """Create a client for an already-running diffusion subprocess."""
        return cls(
            metadata,
            request_address,
            response_address,
            proc_manager=proc_manager,
            serving_metadata=serving_metadata,
        )

    def _initialize_client(
        self,
        metadata: StageMetadata,
        request_address: str,
        response_address: str,
        *,
        proc_manager: StageDiffusionProcManager | None = None,
        serving_metadata: RuntimeServingMetadata | None = None,
    ) -> None:
        self._set_stage_metadata(metadata)
        self._proc_manager = proc_manager
        runtime_metadata = serving_metadata or getattr(proc_manager, "serving_metadata", None)
        self.serving_metadata = (
            runtime_metadata if isinstance(runtime_metadata, RuntimeServingMetadata) else RuntimeServingMetadata()
        )
        self._connect_transport(request_address, response_address)

        self._output_queue: asyncio.Queue[OmniRequestOutput] = asyncio.Queue()
        self._rpc_results: dict[str, Any] = {}
        self._pending_rpcs: set[str] = set()
        self._tasks: dict[str, asyncio.Task] = {}
        self._shutting_down = False
        self._engine_dead: bool = False
        self._load_future: asyncio.Future[tuple[int, int, list[str], list[str]]] | None = None

        if self._proc_manager is not None:
            self._start_proc_monitor()

        logger.info(
            "[StageDiffusionClient] stage-%s [rep-%s] initialized (owns_process=%s)",
            self.stage_id,
            self.replica_id,
            self._proc_manager is not None,
        )

    def _set_stage_metadata(self, metadata: StageMetadata) -> None:
        self.stage_id = metadata.stage_id
        self.replica_id = metadata.replica_id
        self.final_output = metadata.final_output
        self.final_output_type = metadata.final_output_type
        self.model_stage = metadata.model_stage
        self.default_sampling_params = metadata.default_sampling_params
        self.prompt_transform_func = metadata.prompt_transform_func
        self.prompt_expand_func = metadata.prompt_expand_func
        self.requires_multimodal_data = getattr(metadata, "requires_multimodal_data", False)
        self.custom_process_input_func = getattr(metadata, "custom_process_input_func", None)
        self.engine_input_source = getattr(metadata, "engine_input_source", [])

    def _connect_transport(self, request_address: str, response_address: str) -> None:
        # Expose the ZMQ addresses on the instance so callers (e.g.
        # ``StagePool._client_input_addr``) can identify the diffusion
        # replica by its bound address.
        self.request_address = request_address
        self.response_address = response_address

        self._zmq_ctx = zmq.Context()
        self._request_socket = self._zmq_ctx.socket(zmq.PUSH)
        self._request_socket.bind(request_address)
        self._response_socket = self._zmq_ctx.socket(zmq.PULL)
        self._response_socket.bind(response_address)

        self._response_poller = zmq.asyncio.Poller()
        self._response_poller.register(self._response_socket, zmq.POLLIN)

        self._encoder = OmniMsgpackEncoder()
        self._decoder = OmniMsgpackDecoder()

    # ------------------------------------------------------------------
    # Process monitor (mirrors vLLM's MPClient.start_engine_core_monitor)
    # ------------------------------------------------------------------

    def _start_proc_monitor(self) -> None:
        """Start a daemon thread that watches the subprocess sentinel.

        When the subprocess dies without sending the ZMQ death sentinel
        (e.g. SIGKILL, segfault), this thread sets ``_engine_dead`` so
        subsequent calls raise ``EngineDeadError``.
        """
        # Background thread to detect silent process death (SIGKILL, segfault)
        # where the subprocess cannot send the ZMQ death sentinel.
        # Mirrors MPClient.start_engine_core_monitor() in vLLM.
        proc = self._proc_manager.proc
        self_ref = weakref.ref(self)

        def _monitor() -> None:
            try:
                multiprocessing.connection.wait([proc.sentinel])
            except Exception:
                return
            client = self_ref()
            if client is None or client._shutting_down or client._engine_dead:
                return
            client._engine_dead = True
            logger.error(
                "[StageDiffusionClient] stage-%s [rep-%s] StageDiffusionProc died unexpectedly (exit code %s).",
                client.stage_id,
                client.replica_id,
                proc.exitcode,
            )

        Thread(target=_monitor, daemon=True, name="DiffusionProcMonitor").start()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _drain_responses(self) -> None:
        """Non-blocking drain of all available responses from the subprocess."""
        while True:
            try:
                raw = self._response_socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                break

            # Check for the death sentinel (raw bytes, not msgpack-encoded).
            if raw == StageDiffusionProc.DIFFUSION_PROC_DEAD:
                self._engine_dead = True
                logger.error(
                    "[StageDiffusionClient] stage-%s [rep-%s] received DIFFUSION_PROC_DEAD sentinel from subprocess.",
                    self.stage_id,
                    self.replica_id,
                )
                break

            msg = self._decoder.decode(raw)
            msg_type = msg.get("type")

            if msg_type == "result":
                self._output_queue.put_nowait(msg["output"])
            elif msg_type == "metrics":
                self._output_queue.put_nowait(
                    OmniRequestOutput(
                        request_id=DIFFUSION_METRICS_ONLY_REQUEST_ID,
                        finished=True,
                        metrics=msg.get("metrics") or {},
                    )
                )
            elif msg_type == "rpc_result":
                self._rpc_results[msg["rpc_id"]] = msg["result"]
            elif msg_type == "load_result":
                fut = self._load_future
                if fut is not None and not fut.done():
                    try:
                        waiting = int(msg.get("waiting", 0))
                        running = int(msg.get("running", 0))
                        waiting_ids = list(msg.get("waiting_ids") or [])
                        running_ids = list(msg.get("running_ids") or [])
                        fut.set_result((waiting, running, waiting_ids, running_ids))
                    except (TypeError, ValueError):
                        fut.set_result((0, 0, [], []))
            elif msg_type == "error":
                req_id = msg.get("request_id")
                rpc_id = msg.get("rpc_id")
                error_msg = msg.get("error") or "Unknown diffusion subprocess error."
                status_code = msg.get("status_code")
                error_type = msg.get("error_type")
                logger.error(
                    "[StageDiffusionClient] stage-%s [rep-%s] subprocess error for %s: %s",
                    self.stage_id,
                    self.replica_id,
                    rpc_id or req_id,
                    error_msg,
                )
                # Route RPC errors so collective_rpc_async can unblock.
                if rpc_id is not None and rpc_id in self._pending_rpcs:
                    self._rpc_results[rpc_id] = {
                        "error": True,
                        "reason": error_msg,
                    }
                # Route request errors as error outputs so the Orchestrator
                # sees the request complete (instead of hanging forever).
                if req_id is not None:
                    error_output = OmniRequestOutput.from_error(
                        req_id,
                        error_msg,
                        status_code=status_code,
                        error_type=error_type,
                    )
                    error_output.metrics.update(msg.get("metrics") or {})
                    self._output_queue.put_nowait(error_output)

    # Fields that are subprocess-local and cannot be serialized across
    # process boundaries.  They are recreated in the subprocess with
    # their default values.
    _NON_SERIALIZABLE_FIELDS = frozenset(
        {
            "generator",  # torch.Generator — recreated from seed
            "modules",  # model components — loaded in subprocess
        }
    )

    @staticmethod
    def _sampling_params_to_dict(sampling_params: Any) -> dict[str, Any]:
        """Convert sampling params to a plain dict for serialization.

        Uses ``dataclasses.fields`` + ``getattr`` instead of ``asdict``
        to avoid deep-copying large tensors, and skips fields that
        cannot cross process boundaries.

        When a ``torch.Generator`` is present but ``seed`` is not set,
        the generator's initial seed is extracted so the subprocess can
        recreate an equivalent generator via ``diffusion_model_runner``.
        """
        if is_dataclass(sampling_params) and not isinstance(sampling_params, type):
            result = {
                f.name: getattr(sampling_params, f.name)
                for f in fields(sampling_params)
                if f.name not in StageDiffusionClient._NON_SERIALIZABLE_FIELDS
            }
        elif not isinstance(sampling_params, dict):
            raise TypeError(f"sampling_params is not a dict but {sampling_params.__class__.__name__}")
        else:
            result = {
                k: v for k, v in sampling_params.items() if k not in StageDiffusionClient._NON_SERIALIZABLE_FIELDS
            }

        # Preserve the generator's seed across the process boundary so
        # the subprocess can recreate deterministic random state.
        if result.get("seed") is None:
            generator = (
                getattr(sampling_params, "generator", None)
                if not isinstance(sampling_params, dict)
                else sampling_params.get("generator")
            )
            if generator is not None:
                if isinstance(generator, list) and generator:
                    generator = generator[0]
                if hasattr(generator, "initial_seed"):
                    result["seed"] = generator.initial_seed()

        return result

    # ------------------------------------------------------------------
    # Public API (matches the interface the Orchestrator expects)
    # ------------------------------------------------------------------

    async def add_request_async(
        self,
        request_id: str,
        prompt: OmniPromptType,
        sampling_params: OmniDiffusionSamplingParams,
        kv_sender_info: dict[int, dict[str, Any]] | None = None,
        kv_transfer_params: dict[str, Any] | None = None,
        payload_sender_info: dict[str, Any] | None = None,
    ) -> None:
        if self._engine_dead:
            raise EngineDeadError()
        logger.info(
            "[StageDiffusionClient] stage-%s [rep-%s] add request: %s",
            self.stage_id,
            self.replica_id,
            request_id,
        )
        self._send_request(
            self._encoder.encode(
                {
                    "type": "add_request",
                    "request_id": request_id,
                    "prompt": prompt,
                    "sampling_params": self._sampling_params_to_dict(sampling_params),
                    "kv_sender_info": kv_sender_info,
                    "kv_transfer_params": kv_transfer_params,
                    "payload_sender_info": payload_sender_info,
                }
            )
        )

    def _send_request(self, data: bytes) -> None:
        # The subprocess can die before _engine_dead is set, and a blocking send to it never returns.
        while True:
            try:
                self._request_socket.send(data, flags=zmq.NOBLOCK)
                return
            except zmq.Again:
                if self._proc_manager is not None and not self._proc_manager.proc.is_alive():
                    self._engine_dead = True
                    raise EngineDeadError() from None
                self._request_socket.poll(100, zmq.POLLOUT)

    def get_diffusion_output_nowait(self) -> OmniRequestOutput | None:
        self._drain_responses()
        try:
            return self._output_queue.get_nowait()
        except asyncio.QueueEmpty:
            if self._engine_dead:
                if self._shutting_down:
                    return None
                raise EngineDeadError()
            if self._proc_manager is None:
                return None
            proc = self._proc_manager.proc
            if not self._shutting_down and not proc.is_alive():
                self._engine_dead = True
                exitcode = proc.exitcode
                # One final drain – the last ZMQ frame may have arrived
                # between the first drain and the is_alive() check.
                self._drain_responses()
                try:
                    return self._output_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                if exitcode is not None and exitcode > 128:
                    sig = exitcode - 128
                    logger.warning("StageDiffusionProc was killed by signal %d; treating as external shutdown.", sig)
                    self._shutting_down = True
                    return None
                raise EngineDeadError(f"StageDiffusionProc died unexpectedly (exit code {exitcode})")
            return None

    async def get_dit_load_async(self, *, timeout_s: float = 0.05) -> tuple[int, int, list[str], list[str]] | None:
        # Return ``(num_waiting, num_running, waiting_ids, running_ids)``.
        if self._engine_dead:
            return None
        self._drain_responses()
        if self._load_future is not None and not self._load_future.done():
            self._load_future.cancel()
        self._load_future = asyncio.get_running_loop().create_future()
        try:
            self._request_socket.send(
                self._encoder.encode({"type": "get_load"}),
                flags=zmq.NOBLOCK,
            )
        except zmq.Again:
            logger.debug(
                "[StageDiffusionClient] get_load send would block on stage-%s rep-%s",
                self.stage_id,
                self.replica_id,
            )
            self._load_future.cancel()
            self._load_future = None
            return None
        except Exception:
            logger.debug(
                "[StageDiffusionClient] get_load send failed on stage-%s rep-%s",
                self.stage_id,
                self.replica_id,
                exc_info=True,
            )
            self._load_future.cancel()
            self._load_future = None
            return None

        deadline = time.monotonic() + timeout_s
        try:
            while not self._load_future.done():
                # Poll the response socket for at most the remaining time, then
                # drain (which resolves the future if a load_result arrived).
                remaining = max(deadline - time.monotonic(), 0.0)
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(
                        self._response_poller.poll(timeout=min(remaining * 1000.0, 100.0)),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    break
                self._drain_responses()
                if self._engine_dead:
                    break
            if self._load_future.done() and not self._load_future.cancelled():
                exc = self._load_future.exception()
                if exc is not None:
                    return None
                return self._load_future.result()
            return None
        finally:
            if not self._load_future.done():
                self._load_future.cancel()
            self._load_future = None

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        if self._engine_dead:
            return
        try:
            # The subprocess can die before _engine_dead is set, and a blocking send to it never returns.
            self._request_socket.send(
                self._encoder.encode(
                    {
                        "type": "abort",
                        "request_ids": list(request_ids),
                    }
                ),
                flags=zmq.NOBLOCK,
            )
        except zmq.Again:
            pass

    async def submit_interaction_async(
        self,
        request_id: str,
        interaction: OmniInteractionPrompt,
        timeout: float | None = None,
    ) -> Any:
        """Apply a midway interaction to an active streaming request."""
        return await self.collective_rpc_async(
            "submit_interaction",
            timeout=timeout,
            args=(request_id, interaction),
        )

    async def collective_rpc_async(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Forward control RPCs to the diffusion subprocess."""
        if self._engine_dead:
            raise EngineDeadError()

        # Inject a default profile_prefix that includes stage_id when profiling.
        if method == "profile":
            args_list = list(args)
            is_start = args_list[0] if args_list else True
            profile_prefix = args_list[1] if len(args_list) > 1 else None
            if is_start and profile_prefix is None:
                profile_prefix = f"stage_{self.stage_id}_rep_{self.replica_id}_diffusion_{int(time.time())}"
                if len(args_list) > 1:
                    args_list[1] = profile_prefix
                else:
                    args_list.append(profile_prefix)
                args = tuple(args_list)

        kwargs = kwargs or {}
        rpc_id = uuid.uuid4().hex
        self._send_request(
            self._encoder.encode(
                {
                    "type": "collective_rpc",
                    "rpc_id": rpc_id,
                    "method": method,
                    "timeout": timeout,
                    "args": list(args),
                    "kwargs": kwargs,
                }
            )
        )
        self._pending_rpcs.add(rpc_id)

        deadline = time.monotonic() + timeout if timeout else None
        # Wait for the matching RPC response, buffering result messages.
        try:
            while True:
                self._drain_responses()
                result = self._rpc_results.pop(rpc_id, _MISSING_RPC_RESULT)
                if result is not _MISSING_RPC_RESULT:
                    return result
                proc = self._proc_manager.proc
                if self._engine_dead or not proc.is_alive():
                    self._engine_dead = True
                    raise EngineDeadError(
                        f"StageDiffusionProc died while waiting for "
                        f"collective_rpc '{method}' (exit code {proc.exitcode})"
                    )
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"collective_rpc_async '{method}' timed out after {timeout}s")
                # Block (async) until data arrives on the ZMQ response
                # socket or until the timeout expires, then loop back to
                # drain and check.
                if deadline is not None:
                    poll_timeout_ms = max(int((deadline - time.monotonic()) * 1000), 0)
                else:
                    poll_timeout_ms = 100
                # no exception raised on timeout (capped at 100ms so the
                # engine-dead check still fires regularly).
                await self._response_poller.poll(timeout=min(poll_timeout_ms, 100))
        finally:
            self._pending_rpcs.discard(rpc_id)

    def check_health(self) -> None:
        """Raise ``EngineDeadError`` if the diffusion engine is dead.

        Mirrors the ``check_health`` protocol on vLLM's ``EngineClient``.
        """
        if self._engine_dead:
            raise EngineDeadError(f"Stage-{self.stage_id} diffusion subprocess is dead")
        if self._proc_manager is None:
            return
        proc = self._proc_manager.proc
        if not proc.is_alive():
            self._engine_dead = True
            raise EngineDeadError(
                f"Stage-{self.stage_id} diffusion subprocess is not alive (exit code: {proc.exitcode})."
            )

    def shutdown(self) -> None:
        self._shutting_down = True
        shutdown_requested = False
        try:
            # A blocking send never returns once the subprocess is gone.
            self._request_socket.send(self._encoder.encode({"type": "shutdown"}), flags=zmq.NOBLOCK)
            shutdown_requested = True
        except Exception:
            pass

        if self._proc_manager is not None and self._proc_manager.proc.is_alive():
            if self._proc_manager.distributed_executor_backend == "ray":
                # Let the subprocess kill its remote actors before terminating it.
                stopped = shutdown_requested and self._proc_manager.wait_for_shutdown(timeout=10.0)
                if not stopped:
                    logger.warning(
                        "Stage-%d Ray diffusion subprocess did not stop within %.1fs; "
                        "falling back to signal-based shutdown",
                        self.stage_id,
                        10.0,
                    )
                    self._proc_manager.shutdown(timeout=10.0)
            elif current_omni_platform.is_npu() and self._proc_manager.uses_multiproc:
                # Allow the executor's 60s worker grace, its two 5s escalation
                # windows, and stage finalization before signalling the tree.
                stopped = shutdown_requested and self._proc_manager.wait_for_shutdown(timeout=80.0)
                if not stopped:
                    self._proc_manager.shutdown(timeout=10.0)
            else:
                self._proc_manager.shutdown(timeout=10.0)

        self._request_socket.close(linger=0)
        self._response_socket.close(linger=0)
        self._zmq_ctx.term()
