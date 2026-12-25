# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Stage Core Process for vLLM-Omni V1 architecture.

StageEngineCoreProc inherits from vLLM's EngineCoreProc and runs the engine core
busy loop in a subprocess, communicating with StageEngineCoreClient via ZMQ.
"""

from __future__ import annotations

import contextlib
import math
import os
import signal
from collections.abc import Iterable, Mapping
from typing import Any

import msgspec
import vllm.v1.engine.core as _vllm_engine_core_module
from vllm.config import VllmConfig
from vllm.logger import configure_logging, init_logger
from vllm.transformers_utils.config import (
    maybe_register_config_serialize_by_value,
)
from vllm.utils.system_utils import (
    decorate_logs,
    set_process_title,
)
from vllm.v1.engine import EngineCoreRequestType, FinishReason
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.engine.utils import (
    EngineZmqAddresses,
    SignalCallback,
)
from vllm.v1.executor.uniproc_executor import UniProcExecutor

from vllm_omni.distributed.omni_coordinator import create_stage_coord_client
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs, OmniEngineCoreRequest
from vllm_omni.engine.messages import TextInputUpdate
from vllm_omni.engine.stage_init_utils import (
    adapt_request_input_ready,
    maybe_apply_cfg_scheduler_patches,
    set_death_signal,
)
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


_SIGNAL_EXIT_BASE = 128


def _has_input_stream(request: Any) -> bool:
    payload = getattr(request, "additional_information", None)
    entries = payload if isinstance(payload, dict) else getattr(payload, "entries", {})
    native = getattr(request, "model_intermediate_buffer", None) or {}
    return "input_stream" in native or any(key == "input_stream" or key.startswith("input_stream.") for key in entries)


def _install_phase_locks(kwargs: dict[str, Any], local_dp_rank: int) -> None:
    """Wrap ``kwargs["executor_class"]`` with the SH/EX phase-lock guard.

    Fail-closed: ``parallel_stage_init`` promises that every memory-mutating
    init phase in this child runs under the per-device locks, so a missing
    ``vllm_config`` or ``executor_class`` must abort the launch rather than
    silently proceed with an unguarded parallel initialization.
    """
    from vllm_omni.engine.stage_phase_lock import (
        DevicePhaseLock,
        wrap_executor_with_phase_locks,
    )

    missing = [key for key in ("vllm_config", "executor_class") if kwargs.get(key) is None]
    if missing:
        raise RuntimeError(
            f"parallel_stage_init is enabled but EngineCore kwargs are missing {missing}, "
            "so the SH/EX phase-lock guard cannot be installed. Refusing to run an "
            "unguarded parallel initialization; fix the launch plumbing or disable "
            "parallel_stage_init."
        )
    locker = DevicePhaseLock.from_child(kwargs["vllm_config"], local_dp_rank)
    kwargs["executor_class"] = wrap_executor_with_phase_locks(kwargs["executor_class"], locker)
    logger.info(
        "[StageEngineCoreProc] parallel_stage_init: SH/EX phase locks on devices %s",
        locker.device_ids,
    )


def _signal_exit_code(signum: int) -> int:
    """Return the conventional process exit code for signal-driven exits."""
    return _SIGNAL_EXIT_BASE + signum


def _bind_first_audio_sink(model_executor: Any, output_queue: Any, scheduler: Any) -> bool:
    """Bind in-process first audio to the generic engine output sink."""
    from vllm_omni.worker.first_audio_sender import engine_output_queue_sink, supports_in_process_first_audio

    if not supports_in_process_first_audio(model_executor.vllm_config, type(model_executor)):
        return False
    worker = getattr(getattr(model_executor, "driver_worker", None), "worker", None)
    model_runner = getattr(worker, "model_runner", None)
    model_state = getattr(model_runner, "model_state", None)
    model = getattr(model_runner, "model", None)
    decodes_audio = getattr(model, "first_frame_decoder", None) is not None or (
        getattr(model, "stream_decoder", None) is not None and bool(getattr(model, "stream_first_audio", False))
    )
    if decodes_audio and hasattr(model_state, "set_first_audio_sink"):
        assert model_state is not None
        model_state.set_first_audio_sink(engine_output_queue_sink(output_queue, scheduler))
        return True
    return False


def _release_runner_session_window(worker: Any, session_id: str) -> None:
    worker = getattr(worker, "worker", worker)
    model = worker.model_runner.get_model()
    release = getattr(model, "release_session_window", None)
    if release is not None:
        release(session_id)


def _release_runner_shm_resources(worker: Any, request_ids: list[str]) -> int:
    worker = getattr(worker, "worker", worker)
    release = getattr(getattr(worker, "model_runner", None), "release_omni_shm_resources", None)
    return 0 if release is None else release(request_ids)


def _bind_native_data_plane_ready_sink(model_executor: Any, scheduler: Any, input_queue: Any = None) -> bool:
    """Bind the TP1 in-process runner control plane directly to its scheduler."""
    if not isinstance(model_executor, UniProcExecutor):
        return False
    parallel_config = model_executor.vllm_config.parallel_config
    if parallel_config.tensor_parallel_size != 1 or parallel_config.pipeline_parallel_size != 1:
        return False
    driver_worker = getattr(model_executor, "driver_worker", None)
    worker = getattr(driver_worker, "worker", None)
    model_runner = getattr(worker, "model_runner", None)
    data_plane = getattr(model_runner, "_omni_data_plane", None)
    sink = getattr(scheduler, "enqueue_omni_connector_output", None)
    if data_plane is None or not callable(sink):
        return False

    def sink_and_wake(output: Any) -> None:
        sink(output)
        # WAKEUP only unblocks the idle wait. has_requests() stays true while
        # the inbox holds this failure, so the next step emits it.
        if input_queue is not None:
            try:
                input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))
            except Exception:
                logger.debug("Failed to wake engine core for connector output", exc_info=True)

    data_plane.set_omni_connector_output_sink(sink_and_wake)
    return True


def _extend_handshake_timeout(timeout_s: float) -> None:
    """Let this engine core wait at least ``timeout_s`` for the front-end's init message.

    ``EngineCoreProc.startup_handshake`` reads the module global at call time,
    and a stage process hosts exactly one engine core.
    """
    minutes = math.ceil(timeout_s / 60)
    if minutes > _vllm_engine_core_module.HANDSHAKE_TIMEOUT_MINS:
        _vllm_engine_core_module.HANDSHAKE_TIMEOUT_MINS = minutes


class StageEngineCoreProc(EngineCoreProc):
    """Stage-specific engine core process for vLLM-Omni.

    Inherits from EngineCoreProc and provides its own ``run_stage_core``
    entry point for launching in a subprocess.  Does **not** delegate to
    ``EngineCoreProc.run_engine_core()``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        current_omni_platform.prepare_stage_engine()
        super().__init__(*args, **kwargs)
        config = self.vllm_config.model_config
        model_cls, _ = config.registry.resolve_model_cls(config.architectures, config)
        self._input_stream_factory = getattr(model_cls, "create_input_stream", None)
        self._early_input_prefetch = None
        self._early_request_prefetch = None
        self._finish_request_prefetch = None
        if isinstance(self.model_executor, UniProcExecutor):
            worker = getattr(getattr(self.model_executor, "driver_worker", None), "worker", None)
            model_runner = getattr(worker, "model_runner", None)
            model = getattr(model_runner, "model", None)
            ext_client = getattr(getattr(model_runner, "model_state", None), "external_encoder_client", None)
            prefetcher = getattr(ext_client, "prefetcher", None)
            self._early_input_prefetch = getattr(model, "early_input_prefetch", None)
            self._early_request_prefetch = getattr(model, "early_request_prefetch", None) or getattr(
                prefetcher, "prefetch_request", None
            )
            self._finish_request_prefetch = getattr(model, "finish_request_prefetch", None) or getattr(
                prefetcher, "finish_requests", None
            )
            release_prefix = getattr(model, "release_encoder_prefix_features", None) or getattr(
                prefetcher, "release_request_features", None
            )
            if callable(release_prefix) and hasattr(self.scheduler, "release_encoder_prefix_features"):
                self.scheduler.release_encoder_prefix_features = release_prefix
            ready_hook = adapt_request_input_ready(
                getattr(model, "input_ready", None),
                getattr(model, "request_input_ready", None) or getattr(prefetcher, "is_request_ready", None),
            )
            if ready_hook is not None and hasattr(self.scheduler, "request_input_ready"):
                self.scheduler.request_input_ready = ready_hook
                if hasattr(self.scheduler, "input_defer_seconds"):
                    default_defer = 0.0 if ext_client is None else ext_client.input_defer_seconds
                    self.scheduler.input_defer_seconds = getattr(model, "input_defer_seconds", default_defer)
                if hasattr(self.scheduler, "flush_encoder_inputs"):
                    self.scheduler.flush_encoder_inputs = getattr(model, "flush_encoder_inputs", None)
        _bind_first_audio_sink(self.model_executor, self.output_queue, self.scheduler)
        if _bind_native_data_plane_ready_sink(self.model_executor, self.scheduler, self.input_queue):
            logger.info("Bound native MRv2 connector readiness directly to the scheduler inbox.")

    def add_request(self, request: Any, request_wave: int = 0) -> None:
        """Validate native input before admitting the request to the scheduler."""
        stream = None
        if _has_input_stream(request):
            factory = self._input_stream_factory
            if factory is None:
                self._send_input_stream_error(request, "This model does not support text input append")
                return
            try:
                stream = factory(request, self.vllm_config)
            except Exception as exc:
                logger.exception("Rejecting request %s during input stream validation", request.request_id)
                self._send_input_stream_error(request, str(exc))
                return

        try:
            super().add_request(request, request_wave)
        except Exception:
            self._release_request_prefetch(request.request_id)
            raise
        is_finished = getattr(request, "is_finished", None)
        finished = bool(callable(is_finished) and is_finished())
        scheduler_requests = getattr(self.scheduler, "requests", None)
        admitted = not isinstance(scheduler_requests, Mapping) or request.request_id in scheduler_requests
        if finished or not admitted:
            self._release_request_prefetch(request.request_id)
        elif stream is not None:
            self.scheduler.register_input_stream(request.request_id, stream)

    def _release_request_prefetch(self, request_ids: Iterable[str] | str) -> None:
        finish_prefetch = getattr(self, "_finish_request_prefetch", None)
        if not callable(finish_prefetch) or not request_ids:
            return
        req_ids = {request_ids} if isinstance(request_ids, str) else set(request_ids)
        if not req_ids:
            return
        try:
            finish_prefetch(req_ids)
        except Exception:  # noqa: BLE001
            logger.debug("External encoder prefetch cleanup failed for %s", req_ids, exc_info=True)

    def _send_input_stream_error(self, request: Any, reason: str) -> None:
        self._release_request_prefetch(request.request_id)
        self.output_queue.put_nowait(
            (
                request.client_index,
                OmniEngineCoreOutputs(
                    finished_requests={request.request_id},
                    outputs=[
                        OmniEngineCoreOutput(
                            request_id=request.request_id,
                            new_token_ids=[],
                            finish_reason=FinishReason.ERROR,
                            stop_reason=reason,
                        )
                    ],
                ),
            )
        )

    def _handle_client_request(self, request_type: EngineCoreRequestType, request: Any) -> None:
        super()._handle_client_request(request_type, request)
        if request_type == EngineCoreRequestType.ABORT:
            # The eager abort queue can run before earlier ADDs are drained.
            # Only this FIFO dispatch fences those appends and permits ID reuse.
            release_overflowed = getattr(self.scheduler, "release_overflowed_requests", None)
            if release_overflowed is not None:
                release_overflowed(request)
            self._release_request_prefetch(request)

    def omni_release_session_window(self, session_id: str) -> None:
        policy = getattr(self.scheduler, "_window_policy", None)
        if policy is not None:
            policy.release_session(session_id)
            self.model_executor.collective_rpc(_release_runner_session_window, args=(session_id,))

    def omni_append_text(self, update: TextInputUpdate | dict[str, object]) -> dict[str, object]:
        """Accept an append on the engine loop, ordered with ADD and ABORT."""
        try:
            if not isinstance(update, TextInputUpdate):
                update = msgspec.convert(update, type=TextInputUpdate)
            self.scheduler.append_text(update)
        except (ValueError, msgspec.ValidationError) as exc:
            return {"error": str(exc)}
        return {"accepted": True}

    def omni_release_request_resources(self, request_ids: list[str]) -> None:
        """Release this stage's inter-stage transfer resources for *request_ids*.

        Invoked over the UTILITY channel by the orchestrator once every stage
        has finished with the request. Idempotent and safe for unknown ids.
        """
        if request_ids and getattr(self.scheduler, "_native_data_plane", False):
            try:
                self.model_executor.collective_rpc(_release_runner_shm_resources, args=(list(request_ids),))
            except Exception as e:
                logger.warning("omni_release_request_resources(%s) failed: %s", request_ids, e)

    def preprocess_add_request(self, request: OmniEngineCoreRequest) -> tuple[Any, int]:
        """Preserve omni payloads when vLLM builds its scheduler request."""
        scheduler_request, current_wave = super().preprocess_add_request(request)
        scheduler_request.additional_information = request.additional_information
        scheduler_request.external_req_id = getattr(request, "external_req_id", request.request_id)
        scheduler_request.payload_sender_info = getattr(request, "payload_sender_info", None)
        # Lift the client-side extra_args opt-in onto the typed field here:
        # frontends that build a plain EngineCoreRequest (input processors,
        # run-request ingestion) never see the omni wire field.
        return_hidden_states = bool(getattr(request, "return_hidden_states", False))
        if not return_hidden_states:
            extra_args = getattr(getattr(request, "sampling_params", None), "extra_args", None)
            return_hidden_states = bool(isinstance(extra_args, dict) and extra_args.get("return_hidden_states"))
        scheduler_request.return_hidden_states = return_hidden_states
        prefetch = getattr(self, "_early_input_prefetch", None)
        buffer = getattr(request, "model_intermediate_buffer", None)
        if callable(prefetch) and isinstance(buffer, dict):
            try:
                prefetch(buffer)
            except Exception:  # noqa: BLE001
                logger.debug("Native input prefetch failed for %s", request.request_id, exc_info=True)
        request_prefetch = getattr(self, "_early_request_prefetch", None)
        if callable(request_prefetch):
            try:
                request_prefetch(scheduler_request)
            except Exception:  # noqa: BLE001
                logger.debug("External encoder request prefetch failed for %s", request.request_id, exc_info=True)
        return scheduler_request, current_wave

    def omni_update_dit_load(self, dit_load: dict) -> None:
        """Receive DiT load snapshot via UTILITY ZMQ channel.

        Called by ``EngineCore._handle_client_request`` when the Orchestrator
        sends a UTILITY request with ``method_name="omni_update_dit_load"``.
        vLLM's ``getattr(self, method_name)`` discovers this method via the
        MRO (``StageEngineCoreProc`` -> ``EngineCoreProc`` -> ``EngineCore``),
        so no vLLM patch is needed.
        """
        if isinstance(dit_load, dict):
            for key in ("waiting_ids", "running_ids"):
                ids = dit_load.get(key)
                if ids is not None and not isinstance(ids, frozenset):
                    dit_load[key] = frozenset(ids)

        scheduler = getattr(self, "scheduler", None)
        if scheduler is None:
            logger.warning("[OmniDTPS] omni_update_dit_load dropped: engine has no scheduler yet")
            return
        update_fn = getattr(scheduler, "update_dit_load", None)
        if update_fn is not None:
            update_fn(dit_load)

    @staticmethod
    def run_stage_core(
        *args: Any,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
        omni_coordinator_address: str | None = None,
        omni_stage_id: int | None = None,
        omni_replica_id: int = 0,
        omni_parallel_stage_init: bool = False,
        omni_handshake_timeout_s: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Launch StageEngineCoreProc busy loop in background process.

        Omni-specific kwargs:
          - ``omni_coordinator_address``: ROUTER address of the head-side
            :class:`OmniCoordinator`. When provided, this subprocess
            instantiates an :class:`OmniCoordClientForStage` after the
            HELLO/INIT/READY handshake completes and reports its status +
            queue length via heartbeats. The hook is wired so each
            heartbeat refreshes ``queue_length`` from the live scheduler.
          - ``omni_stage_id``: logical stage id this replica belongs to.
            Required when ``omni_coordinator_address`` is provided.
          - ``omni_replica_id``: cluster-unique replica id within the
            stage (assigned by :class:`OmniMasterServer`). Used for
            logging / metrics only.
          - ``omni_handshake_timeout_s``: how long to wait for the
            front-end's init message. A launcher that spawns every stage
            first and then completes their handshakes one by one answers a
            later stage only after the earlier stages are ready, which can
            exceed vLLM's fixed 5-minute wait.
        """
        signal_callback: SignalCallback | None = None
        vllm_config: VllmConfig = kwargs["vllm_config"]
        if logging_config := getattr(vllm_config, "logging_config", None):
            configure_logging(logging_config)

        maybe_register_config_serialize_by_value()

        # Register vllm-omni reasoning parsers (e.g. step_audio) in this
        # subprocess so they are available when the engine core resolves
        # ``--reasoning-parser``.  The main process already registered them
        # at import time, but the forked subprocess starts with a fresh
        # ReasoningParserManager.
        try:
            import vllm_omni.reasoning  # noqa: F401
        except ImportError:
            logger.warning(
                "Failed to import vllm_omni.reasoning in subprocess; "
                "custom reasoning parsers (e.g. step_audio) will not be "
                "available."
            )

        engine_core: StageEngineCoreProc | None = None
        coord_client = None
        try:
            # NOTE: previous revisions hardcoded data_parallel_size=1 here
            # (TODO referencing issue #984). The hardcoding has been removed
            # so the DP fields propagate through from the caller exactly
            # like upstream vLLM.

            stage_label = f"stage{omni_stage_id}" if omni_stage_id is not None else "noid"
            set_death_signal(signal.SIGTERM)
            set_process_title(f"StageEngineCoreProc_{stage_label}_replica{omni_replica_id}_DP{dp_rank}")
            decorate_logs()
            # Workaround for flashinfer/jit-cache version mismatch in CI.
            # The parent process handles this gracefully via ring_globals.py,
            # but the subprocess hits an unprotected import in TopKTopPSampler.
            # Setting this env var allows the same graceful fallback to work.
            os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")
            os.environ["VLLM_OMNI_REPLICA_ID"] = str(max(int(omni_replica_id), 0))

            vllm_config = kwargs.get("vllm_config")
            model_config = getattr(vllm_config, "model_config", None)
            connector = getattr(model_config, "stage_connector_config", None) or {}
            connector_extra = connector.get("extra", {})
            if (
                int(omni_replica_id) == 0
                and getattr(model_config, "model_stage", None) == "code2wav"
                and connector_extra.get(
                    "code2wav_primary_sync_scheduling", connector_extra.get("minicpmo_code2wav_sync_primary", False)
                )
            ):
                vllm_config.scheduler_config.async_scheduling = False
                logger.info("Primary Code2Wav uses synchronous EngineCore scheduling")

            # Patch the decoder type so process_input_sockets (started
            # during __init__) decodes OmniEngineCoreRequest (which
            # carries additional_information) instead of the base
            # EngineCoreRequest.  Must happen BEFORE __init__ because
            # the IO thread creates MsgpackDecoder(EngineCoreRequest)
            # during __init__.
            _vllm_engine_core_module.EngineCoreRequest = OmniEngineCoreRequest
            logger.debug(
                "[StageEngineCoreProc] Patched EngineCoreRequest -> OmniEngineCoreRequest: %s",
                _vllm_engine_core_module.EngineCoreRequest,
            )

            # Multi-API launches answer pre-spawned stages in launch order, so
            # this stage may wait for earlier ones before its handshake reply.
            if omni_handshake_timeout_s is not None:
                _extend_handshake_timeout(omni_handshake_timeout_s)

            # CFG pairing scheduler patches must land before EngineCore builds
            # its Scheduler; gated on the stage's logits_processors and its
            # default sampling extra_args.
            maybe_apply_cfg_scheduler_patches(kwargs.get("vllm_config"))

            # When parallel stage init is enabled, wrap this driver's executor
            # so its memory-mutating phases (load / KV alloc / capture) hold a
            # per-device LOCK_SH and its profiling measurement holds LOCK_EX.
            # The wrapper must be installed here (in the engine-core child):
            # phase boundaries live inside EngineCore.__init__, invisible to the
            # orchestrator. See vllm_omni.engine.stage_phase_lock.
            if omni_parallel_stage_init:
                _install_phase_locks(kwargs, local_dp_rank)

            engine_core = StageEngineCoreProc(
                *args,
                engine_index=dp_rank,
                **kwargs,
            )

            # Each subprocess corresponds to exactly one omni replica with
            # its own OmniMasterServer allocation, so the heartbeat client
            # runs unconditionally — there is no dp_rank-based gating.
            if omni_coordinator_address is not None:
                if omni_stage_id is None:
                    raise ValueError("omni_stage_id must be provided when omni_coordinator_address is set")
                addresses: EngineZmqAddresses = engine_core.addresses
                if not addresses.inputs or not addresses.outputs:
                    raise RuntimeError(
                        "EngineCore handshake did not populate input/output addresses; "
                        "cannot start OmniCoordClientForStage"
                    )
                scheduler = getattr(engine_core, "scheduler", None)
                if scheduler is None:
                    raise RuntimeError("EngineCore scheduler is not initialized")
                coord_client = create_stage_coord_client(
                    coord_zmq_addr=omni_coordinator_address,
                    input_addr=addresses.inputs[0],
                    output_addr=addresses.outputs[0],
                    stage_id=int(omni_stage_id),
                    queue_length_getter=scheduler.get_num_unfinished_requests,
                )

            def wakeup_engine() -> None:
                engine_core.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

            signal_callback = SignalCallback(wakeup_engine)

            def signal_handler(signum: int, frame: Any) -> None:
                engine_core.shutdown_state = EngineShutdownState.REQUESTED
                signal_callback.trigger()
                raise SystemExit(_signal_exit_code(signum))

            signal.signal(signal.SIGTERM, signal_handler)
            signal.signal(signal.SIGINT, signal_handler)

            engine_core.run_busy_loop()

        except SystemExit:
            logger.debug("StageEngineCoreProc exiting.")
            raise
        except Exception:
            if engine_core is None:
                logger.exception("StageEngineCoreProc failed to start.")
            else:
                logger.exception("StageEngineCoreProc encountered a fatal error.")
                engine_core._send_engine_dead()
            raise
        finally:
            # Repeated termination signals must not interrupt owner cleanup.
            # The process manager can still enforce its SIGKILL deadline.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                if signal_callback is not None:
                    signal_callback.stop()
                if coord_client is not None:
                    with contextlib.suppress(RuntimeError):
                        coord_client.close()
                if engine_core is not None:
                    engine_core.shutdown()
            finally:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                signal.signal(signal.SIGINT, signal.SIG_DFL)
