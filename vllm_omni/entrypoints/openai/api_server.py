# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OpenAI-compatible API server bootstrap for vLLM-Omni.

This module owns app construction, server startup, app-state initialization,
and route bodies that have not yet moved to endpoint-owned modules."""

import asyncio
import copy
import multiprocessing
import multiprocessing.forkserver as forkserver
import os
import signal
import socket
import time
from argparse import Namespace
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from http import HTTPStatus
from pathlib import Path
from typing import Any

import torch
import uvloop
import vllm.envs as envs
from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.datastructures import State
from starlette.types import ASGIApp, Receive, Scope, Send
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.common.cli_args import make_arg_parser, resolve_default_chat_template_kwargs
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.launchers.app import build_app as build_openai_app
from vllm.entrypoints.launchers.launcher import serve_http
from vllm.entrypoints.launchers.launcher import setup_server as setup_openai_server
from vllm.entrypoints.launchers.utils.server_utils import get_uvicorn_log_config
from vllm.entrypoints.mcp.tool_server import DemoToolServer, MCPToolServer, ToolServer
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.entrypoints.pooling.classify.serving import ServingClassification
from vllm.entrypoints.pooling.embed.serving import ServingEmbedding as OpenAIServingEmbedding
from vllm.entrypoints.pooling.pooling.serving import ServingPooling
from vllm.entrypoints.pooling.scoring.serving import ServingScores
from vllm.entrypoints.scale_out.token_in_token_out.serving import ServingTokens
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.exception_handling.error_response import create_error_response
from vllm.entrypoints.serve.tokenize.serving import ServingTokenization
from vllm.entrypoints.serve.utils.api_utils import (
    load_aware_call,
    process_lora_modules,
    validate_json_request,
    with_cancellation,
)
from vllm.entrypoints.serve.utils.fingerprint import set_default_fingerprint_mode
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.entrypoints.speech_to_text.transcription.serving import (
    OpenAIServingTranscription,
)
from vllm.entrypoints.speech_to_text.translation.serving import (
    OpenAIServingTranslation,
)
from vllm.logger import configure_logging_from_args, init_logger
from vllm.renderers.chat_utils import ChatTemplateConfig, load_chat_template
from vllm.renderers.online_derenderer import OnlineDerenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.types import MultiModalRequestPolicy
from vllm.tasks import POOLING_TASKS
from vllm.tool_parsers import ToolParserManager
from vllm.utils import random_uuid
from vllm.utils.system_utils import decorate_logs, set_process_title
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

from vllm_omni.config.endpoint_policy import (
    OmniServingCapability,
    shutdown_full_pipeline_routes,
    shutdown_unsupported_routes,
)
from vllm_omni.config.speech_cache import SpeechCacheConfig
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.engine.stage_init_utils import set_death_signal
from vllm_omni.engine.stage_runtime import OmniClientConfig
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.duplex.warmup import (
    _warmup_duplex_realtime,
    lookup_duplex_plugin,
    startup_warmup_kind,
)
from vllm_omni.entrypoints.duplex_omni import DuplexOmni
from vllm_omni.entrypoints.openai import app_state as openai_app_state
from vllm_omni.entrypoints.openai.batch_serving import OmniOpenAIServingChatBatch
from vllm_omni.entrypoints.openai.chat.api_router import (
    _validate_chat_completion_raw_body as _validate_chat_completion_raw_body,
)
from vllm_omni.entrypoints.openai.chat.api_router import create_batch_chat_completion as create_batch_chat_completion
from vllm_omni.entrypoints.openai.chat.api_router import create_chat_completion as create_chat_completion
from vllm_omni.entrypoints.openai.chat.api_router import router as chat_router
from vllm_omni.entrypoints.openai.chat_template import _load_model_chat_template_json
from vllm_omni.entrypoints.openai.errors import (
    _unsupported_api_response,
)
from vllm_omni.entrypoints.openai.images.api_router import edit_images as edit_images
from vllm_omni.entrypoints.openai.images.api_router import generate_images as generate_images
from vllm_omni.entrypoints.openai.images.api_router import router as images_router
from vllm_omni.entrypoints.openai.images.api_router import segment_image as segment_image
from vllm_omni.entrypoints.openai.live.serving import init_live_app_state, serve_live_session
from vllm_omni.entrypoints.openai.models import serving as openai_models_serving
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest as OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.protocol.images import ImageGenerationRequest as ImageGenerationRequest
from vllm_omni.entrypoints.openai.protocol.rollout import (
    CreateSessionRequest,
    RolloutStepRequest,
)
from vllm_omni.entrypoints.openai.protocol.run import RunRequest
from vllm_omni.entrypoints.openai.realtime.api_router import realtime_websocket as realtime_websocket
from vllm_omni.entrypoints.openai.realtime.api_router import router as realtime_router
from vllm_omni.entrypoints.openai.realtime.duplex.serving import OmniDuplexSessionHandler
from vllm_omni.entrypoints.openai.realtime.turn.serving import TurnRealtimeHandler
from vllm_omni.entrypoints.openai.rollout_session import (
    RolloutSessionCapacityError,
    RolloutSessionClosedError,
    RolloutSessionNotFoundError,
)
from vllm_omni.entrypoints.openai.serving_audio_generate import OmniOpenAIServingAudioGenerate
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat
from vllm_omni.entrypoints.openai.serving_rl_rollout import ServingRLRollout
from vllm_omni.entrypoints.openai.serving_run import ServingRun, run_endpoint_restrictions
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.entrypoints.openai.serving_speech_stream import OmniStreamingSpeechHandler
from vllm_omni.entrypoints.openai.serving_video import (
    OmniOpenAIServingVideo,
)
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler
from vllm_omni.entrypoints.openai.serving_video_stream import create_streaming_video_handler
from vllm_omni.entrypoints.openai.speech.api_router import create_audio_generate as create_audio_generate
from vllm_omni.entrypoints.openai.speech.api_router import create_speech as create_speech
from vllm_omni.entrypoints.openai.speech.api_router import create_speech_batch as create_speech_batch
from vllm_omni.entrypoints.openai.speech.api_router import delete_voice as delete_voice
from vllm_omni.entrypoints.openai.speech.api_router import list_voices as list_voices
from vllm_omni.entrypoints.openai.speech.api_router import router as speech_router
from vllm_omni.entrypoints.openai.speech.api_router import streaming_speech as streaming_speech
from vllm_omni.entrypoints.openai.speech.api_router import upload_voice as upload_voice
from vllm_omni.entrypoints.openai.storage import STORAGE_MANAGER
from vllm_omni.entrypoints.openai.utils import get_stage_type
from vllm_omni.entrypoints.openai.video.analysis import estimate_video_bodies as estimate_video_bodies
from vllm_omni.entrypoints.openai.video.analysis import estimate_video_depth as estimate_video_depth
from vllm_omni.entrypoints.openai.video.analysis import router as video_analysis_router
from vllm_omni.entrypoints.openai.video.analysis import segment_video as segment_video
from vllm_omni.entrypoints.openai.video.generation.api_router import create_video as create_video
from vllm_omni.entrypoints.openai.video.generation.api_router import create_video_sync as create_video_sync
from vllm_omni.entrypoints.openai.video.generation.api_router import delete_video as delete_video
from vllm_omni.entrypoints.openai.video.generation.api_router import download_video as download_video
from vllm_omni.entrypoints.openai.video.generation.api_router import list_videos as list_videos
from vllm_omni.entrypoints.openai.video.generation.api_router import retrieve_video as retrieve_video
from vllm_omni.entrypoints.openai.video.generation.api_router import router as video_generation_router
from vllm_omni.entrypoints.openai.video.generation.helpers import (
    _latent_source_sweep,
    _video_expiry,
)
from vllm_omni.entrypoints.openai.video.generation.helpers import _parse_video_form as _parse_video_form
from vllm_omni.entrypoints.openai.video.proxy_ingress import live_proxy_spec
from vllm_omni.entrypoints.openpi.serving import ServingRealtimeRobotOpenPI
from vllm_omni.entrypoints.positronic import router as positronic_router
from vllm_omni.entrypoints.serve import weight_transfer_api
from vllm_omni.entrypoints.serve.omni_control.api_router import (
    omni_sleep as omni_sleep,
)
from vllm_omni.entrypoints.serve.omni_control.api_router import (
    omni_wakeup as omni_wakeup,
)
from vllm_omni.entrypoints.serve.omni_control.api_router import (
    router as omni_control_router,
)
from vllm_omni.entrypoints.serve.omni_control.protocol import (
    OmniSleepRequest as OmniSleepRequest,
)
from vllm_omni.entrypoints.serve.omni_control.protocol import (
    OmniWakeupRequest as OmniWakeupRequest,
)
from vllm_omni.entrypoints.serve.profile.api_router import (
    router as profiler_router,
)
from vllm_omni.entrypoints.serve.profile.api_router import (
    start_profile as start_profile,
)
from vllm_omni.entrypoints.serve.profile.api_router import (
    stop_profile as stop_profile,
)
from vllm_omni.entrypoints.serve.profile.protocol import ProfileRequest as ProfileRequest
from vllm_omni.entrypoints.serve.profile.utils import _should_enable_profiler_endpoints
from vllm_omni.entrypoints.serve.utils.errors import (
    _create_engine_error_json_response,
    _register_omni_exception_handlers,
)
from vllm_omni.entrypoints.serve.utils.guards import (
    _reject_process_local_state_with_multiple_api_workers as _reject_process_local_state_with_multiple_api_workers,
)
from vllm_omni.entrypoints.serve.utils.routes import (
    _remove_route_from_router,
    remove_route_from_app,
)
from vllm_omni.entrypoints.utils import PureDiffusionLauncherAdapter, mark_serve_cli_args
from vllm_omni.errors import OmniClientError, WeightUpdateUnavailableError
from vllm_omni.utils.forced_aligner import build_forced_aligner_config
from vllm_omni.utils.tracking_parser import TrackingArgumentParser, TrackingNamespace

logger = init_logger(__name__)
router = APIRouter()
router.include_router(positronic_router)


async def omni_run_server(args, **uvicorn_kwargs) -> None:
    """Run a single-worker API server.

    Unified entry point that automatically handles both LLM and Diffusion models
    through AsyncOmni, which manages multi-stage pipelines.
    """
    # Suppress Pydantic serialization warnings globally for multimodal content
    # (e.g., when ChatMessage.content is a list instead of str)
    import warnings as warnings_module

    warnings_module.filterwarnings("ignore", message=".*Pydantic.*serialization.*", category=UserWarning)
    warnings_module.filterwarnings("ignore", message=".*PydanticSerializationUnexpectedValue.*", category=UserWarning)

    # Add process-specific prefix to stdout and stderr.
    decorate_logs("APIServer", skip_if_decorated=True)

    listen_address, sock = setup_openai_server(args, reuse_port=False)

    # Unified use of omni_run_server_worker, AsyncOmni automatically handles LLM and Diffusion models
    await omni_run_server_worker(listen_address, sock, args, **uvicorn_kwargs)


def _own_reuseport_socket(sock: socket.socket, client_count: int) -> socket.socket:
    """Give this API server its own SO_REUSEPORT listener on the shared address.

    All API servers accepting from the one inherited socket lets whichever
    wakes first take a whole burst of connections (the event loop accepts
    in a loop), and keep-alive then pins that imbalance for the connections'
    lifetime. Separate reuseport listeners let the kernel spread connections
    by hash. The inherited socket is bound but never listened on, so it
    receives nothing.
    """
    if client_count <= 1:
        return sock
    if sock.family not in (socket.AF_INET, socket.AF_INET6):
        return sock
    reuseport = getattr(socket, "SO_REUSEPORT", None)
    if reuseport is None:
        return sock
    try:
        if not sock.getsockopt(socket.SOL_SOCKET, reuseport):
            return sock
        own = socket.socket(family=sock.family, type=socket.SOCK_STREAM)
        own.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        own.setsockopt(socket.SOL_SOCKET, reuseport, 1)
        own.bind(sock.getsockname()[:2])
    except OSError as e:
        logger.warning("Per-server reuseport listener unavailable (%s); sharing the inherited socket", e)
        return sock
    return own


def run_omni_api_server_worker_proc(
    listen_address: str,
    sock: socket.socket,
    args: TrackingNamespace,
    client_config: dict[str, Any] | None = None,
    **uvicorn_kwargs: object,
) -> None:
    """Entrypoint used by vLLM's API server process manager."""
    set_death_signal(signal.SIGTERM)
    manager_config = client_config or {}
    client_index = int(manager_config.get("client_index", 0))
    all_client_configs = getattr(args, "_omni_stage_client_configs", None)
    if not all_client_configs or not 0 <= client_index < len(all_client_configs):
        raise RuntimeError(f"Missing Omni stage client configuration for API server {client_index}")

    omni_client_config: OmniClientConfig = copy.deepcopy(all_client_configs[client_index])
    omni_client_config["client_count"] = int(manager_config.get("client_count", 1))
    omni_client_config["client_index"] = client_index

    stage_addresses = omni_client_config["stage_addresses"]
    first_stage_id = min(stage_addresses)
    first_replica_id = min(stage_addresses[first_stage_id])
    first_addresses = stage_addresses[first_stage_id][first_replica_id]
    for key in ("input_address", "output_address", "actual_address_pipe", "tensor_queue"):
        if key in manager_config:
            first_addresses[key] = manager_config[key]

    set_process_title("APIServer", str(client_index))
    decorate_logs("APIServer", skip_if_decorated=True)
    sock = _own_reuseport_socket(sock, int(omni_client_config["client_count"]))
    uvloop.run(
        omni_run_server_worker(
            listen_address,
            sock,
            args,
            client_config=omni_client_config,
            **uvicorn_kwargs,
        )
    )


def _limit_api_server_torch_threads() -> None:
    """Limit the process-wide Torch pool at API worker startup.

    The API process runs small host-side tensor ops per output (audio chunk
    concatenation, copies) whose parallel regions leave the OpenMP workers
    spinning; with the default one-thread-per-CPU pool that pinned 7-8 cores per
    API server and starved co-located stage processes. A few threads keep media
    preprocessing (image and video resize/normalize) close to full speed. A
    lower thread count already in effect (e.g. from OMP_NUM_THREADS) is kept.
    Inline diffusion stages share this pool. Set
    VLLM_OMNI_API_SERVER_TORCH_THREADS to a higher cap or zero to disable it.
    """
    value = os.environ.get("VLLM_OMNI_API_SERVER_TORCH_THREADS", "4")
    try:
        limit = int(value)
    except ValueError as exc:
        raise ValueError("VLLM_OMNI_API_SERVER_TORCH_THREADS must be a non-negative integer") from exc
    if limit < 0:
        raise ValueError("VLLM_OMNI_API_SERVER_TORCH_THREADS must be a non-negative integer")
    if limit:
        torch.set_num_threads(min(limit, torch.get_num_threads()))


async def omni_run_server_worker(
    listen_address: str,
    sock: socket.socket,
    args: TrackingNamespace,
    client_config: OmniClientConfig | None = None,
    **uvicorn_kwargs: object,
) -> None:
    """Run a single API server worker."""
    _limit_api_server_torch_threads()
    api_server_count = _resolve_api_server_count(args, client_config)

    if args.tool_parser_plugin and len(args.tool_parser_plugin) > 3:
        ToolParserManager.import_tool_parser(args.tool_parser_plugin)
    if args.reasoning_parser_plugin and len(args.reasoning_parser_plugin) > 3:
        from vllm.reasoning import ReasoningParserManager

        ReasoningParserManager.import_reasoning_parser(args.reasoning_parser_plugin)

    # In vllm-omni's multi-process architecture, create_engine_config() runs
    # in the subprocess (StageEngineCoreProc), not in the API server process.
    # Propagate reasoning_parser from CLI args into structured_outputs_config
    # here so that OmniOpenAIServingChat receives the correct value.
    # (Upstream vLLM does this in EngineArgs.create_engine_config().)
    if hasattr(args, "reasoning_parser") and args.reasoning_parser:
        if not args.structured_outputs_config.reasoning_parser:
            args.structured_outputs_config.reasoning_parser = args.reasoning_parser

    # Load logging config for uvicorn if specified
    log_config = get_uvicorn_log_config(args)
    if log_config is not None:
        uvicorn_kwargs["log_config"] = log_config
    if getattr(args, "disable_websocket_compression", False):
        uvicorn_kwargs["ws_per_message_deflate"] = False

    async with (
        build_async_omni(
            args,
            client_config=client_config,
        ) as engine_client,
        AsyncExitStack() as server_lifecycle,
    ):
        server_lifecycle.callback(sock.close)
        supported_tasks: tuple[str, ...]
        if hasattr(engine_client, "get_supported_tasks"):
            supported_tasks = tuple(await engine_client.get_supported_tasks())
        else:
            supported_tasks = ("generate",)
        if not supported_tasks:
            # Only default to "generate" when get_supported_tasks is not implemented;
            # TTS-only models intentionally return an empty set.
            if not hasattr(engine_client, "get_supported_tasks"):
                supported_tasks = ("generate",)

        # OMNI: Pass supported_tasks to build_app (required by upstream vLLM)
        app = build_openai_app(args, supported_tasks)
        provider = getattr(getattr(engine_client, "engine", None), "tracer_provider", None)
        if provider is not None:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            from vllm_omni.tracing import TraceContextMiddleware

            # Upstream build_app may already have cached the uninstrumented stack.
            app.middleware_stack = None
            FastAPIInstrumentor.instrument_app(
                app,
                tracer_provider=provider,
                exclude_spans=["send", "receive"],
                excluded_urls="health,healthz,metrics",
            )
        app.state.api_server_count = api_server_count

        # OMNI: Remove upstream routes that we override with omni-specific handlers
        remove_route_from_app(app, "/v1/chat/completions", {"POST"})
        remove_route_from_app(app, "/v1/chat/completions/batch", {"POST"})
        remove_route_from_app(app, "/v1/models", {"GET"})  # Remove upstream /v1/models to use omni's handler
        remove_route_from_app(app, "/health", {"GET"})
        app.include_router(router)
        get_od_config = getattr(engine_client, "get_diffusion_od_config", None)
        od_config = get_od_config() if callable(get_od_config) else None
        model_class_name = getattr(od_config, "model_class_name", None) or getattr(args, "model_class_name", None)
        if model_class_name == "Motubrain2Pipeline":
            from vllm_omni.entrypoints.motubrain2 import router as motubrain2_router

            app.include_router(motubrain2_router)
        if model_class_name == "SeedVR2Pipeline":
            from vllm_omni.diffusion.models.seedvr2.long_video import register_routes

            register_routes(app, args.port)

        # OMNI: Mount the weight-transfer admin routes only when the feature
        # is enabled via weight_transfer_config (mirrors upstream vLLM, which
        # keeps weight-mutation endpoints behind an explicit opt-in).
        if getattr(engine_client, "weight_transfer_enabled", False):
            weight_transfer_api.register_routes(app, api_server_count)

        # OMNI: Override upstream exception handlers with Omni-aware versions
        # that understand the multi-stage orchestrator lifecycle.
        _register_omni_exception_handlers(app)

        await omni_init_app_state(engine_client, app.state, args)

        # Complete the configured video request before serve_http can expose
        # /health or admit user traffic. Failure unwinds the engine context.
        video_warmup_request = getattr(args, "video_output_warmup", None)
        if video_warmup_request is not None:
            video_output_handler = getattr(app.state, "openai_streaming_video_output", None)
            if video_output_handler is None:
                raise ValueError("--video-output-warmup requires a streaming video output handler")
            await video_output_handler.warmup(
                video_warmup_request,
                timeout=getattr(args, "video_output_warmup_timeout", 180.0),
            )

        # The inherited routes assume a tokenization handler. Pure diffusion
        # has none; omit those capabilities instead of dereferencing None.
        if getattr(app.state, "serving_tokenization", None) is None:
            remove_route_from_app(app, "/tokenize", {"POST"})
            remove_route_from_app(app, "/detokenize", {"POST"})
            remove_route_from_app(app, "/tokenizer_info", {"GET"})

        # After initializing the app state, shut down any endpoints that are model specific
        if hasattr(engine_client, "endpoint_restrictions"):
            shutdown_unsupported_routes(app, engine_client.endpoint_restrictions)
        else:
            logger.warning("engine client has no endpoint restrictions attribute")

        # Shutdown run requests unless we enabled it directly
        shutdown_unsupported_routes(app, run_endpoint_restrictions())

        # Start background processes
        await STORAGE_MANAGER.start(on_expire=_video_expiry(getattr(app.state, "openai_serving_video", None)))
        server_lifecycle.push_async_callback(STORAGE_MANAGER.stop)
        await server_lifecycle.enter_async_context(
            _latent_source_sweep(getattr(app.state, "openai_serving_video", None))
        )

        # Conditionally register profiler endpoints based on stage YAML configs
        stage_configs = engine_client.stage_configs if hasattr(engine_client, "stage_configs") else None
        if _should_enable_profiler_endpoints(stage_configs):
            logger.warning("Profiler endpoints are enabled. This should ONLY be used for local development!")
            remove_route_from_app(app, "/start_profile", frozenset({"POST"}))
            remove_route_from_app(app, "/stop_profile", frozenset({"POST"}))
            app.include_router(profiler_router)
        elif os.environ.get("VLLM_TORCH_PROFILER_DIR"):
            # Migration diagnostic, not a compatibility path. Profiling moved to
            # ProfilerConfig in vllm-project/vllm#29912 and this variable was
            # removed in vllm-project/vllm#33536 (vLLM v0.16.0). The read below
            # only detects a stale value so we can warn; it does not enable
            # profiling or register the endpoints.
            logger.warning(
                "VLLM_TORCH_PROFILER_DIR is set but is ignored: it was removed in "
                "vLLM v0.16.0 when profiling moved to ProfilerConfig. Profiler "
                "endpoints are registered from a stage's profiler_config, and no "
                "stage declares one, so /start_profile and /stop_profile were "
                'NOT registered. Use --profiler-config \'{"profiler": "torch", '
                '"torch_profiler_dir": "..."}\' or add a profiler_config block to a '
                "stage in your deploy YAML. See docs/contributing/profiling.md."
            )

        # If we are running a stage by itself with no master, we shutdown all endpoints that may
        # require the full pipeline, and also all inference should be done through /v1/run calls
        stage_id = getattr(args, "stage_id", None)
        has_master = (
            getattr(args, "omni_master_address", None) is not None
            and getattr(args, "omni_master_port", None) is not None
        )
        if stage_id is not None and not has_master:
            shutdown_full_pipeline_routes(
                app,
                f"This server runs only stage {stage_id}; send each stage's request to "
                f"{OmniServingCapability.RUN.path} on the server for that stage.",
            )

        vllm_config = await openai_app_state._get_vllm_config(engine_client)

        # Check if pure diffusion mode (vllm_config will be None)
        is_pure_diffusion = vllm_config is None
        if is_pure_diffusion:
            logger.info(
                "Starting vLLM API server without a frontend LLM configuration on %s",
                listen_address,
            )
            # The vLLM 0.27 launcher's shutdown path reads
            # engine_client.vllm_config.shutdown_timeout; AsyncOmni.vllm_config
            # is None for pure diffusion (no comprehension stage), which would
            # crash handle_shutdown and hang teardown. Wrap app.state.engine_client
            # with a shim that only overrides vllm_config and forwards everything
            # else (get_vllm_config still returns None for pure-diffusion detection).
            app.state.engine_client = PureDiffusionLauncherAdapter(
                engine_client,
                shutdown_timeout=getattr(args, "shutdown_timeout", 0),
            )
        else:
            logger.info(
                "Starting vLLM API server %d on %s",
                vllm_config.parallel_config._api_process_rank,
                listen_address,
            )

        if (idle_timeout := getattr(args, "idle_sleep_timeout", None)) is not None:
            if (
                not isinstance(engine_client, AsyncOmni)
                or isinstance(engine_client, DuplexOmni)
                or api_server_count != 1
            ):
                raise ValueError("Idle sleep requires AsyncOmni with one frontend; duplex is unsupported")
            engine_client.enable_idle_sleep(idle_timeout)

        class _TimestampMiddleware:
            """Pure-ASGI outermost wrapper that stamps HTTP request arrival time.

            Wraps the fully-built Starlette app as an outer ASGI layer so no
            Starlette internals (user_middleware, middleware_stack, etc.) are
            touched. Websocket and lifespan scopes pass through unchanged.
            """

            def __init__(self, inner: ASGIApp) -> None:
                self._inner = inner
                self._asgi = TraceContextMiddleware(inner) if provider is not None else inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
                if scope["type"] == "http":
                    scope.setdefault("state", {})
                    scope["state"]["request_timestamp"] = time.time()

                await self._asgi(scope, receive, send)

        # Startup duplex warmup: real /v1/realtime connections wait on this
        # event. Video-required models (AURA) do this by default — one short
        # audio chunk plus one frame — even when warmup_frames is 0. That is
        # not another call to the empty 0.01 s JIT-kernel registry.
        duplex_warmup_frames = 0
        warmup_kind = None
        if isinstance(engine_client, DuplexOmni) and engine_client.engine.duplex_frontend_group_count > 0:
            duplex_cfg = getattr(engine_client, "duplex_session_config", None)
            duplex_warmup_frames = int(getattr(duplex_cfg, "warmup_frames", 0) or 0)
            warmup_kind = startup_warmup_kind(lookup_duplex_plugin(engine_client), duplex_warmup_frames)
        app.state.duplex_warmup_done = asyncio.Event() if warmup_kind is not None else None
        if getattr(args, "duplex_capacity_routing", False):
            from vllm_omni.engine.duplex_omni_engine import DuplexOmniEngine
            from vllm_omni.entrypoints.duplex.relay import start_duplex_relay

            if (
                not isinstance(engine_client, DuplexOmni)
                or not isinstance(engine_client.engine, DuplexOmniEngine)
                or engine_client.duplex_session_config.replica_policy != "least_sessions"
                or engine_client.duplex_capabilities.supports_session_resume is not False
                or client_config is None
            ):
                raise ValueError("--duplex-capacity-routing requires multi-frontend duplex without session resume")
            app.state.duplex_relay = await server_lifecycle.enter_async_context(
                start_duplex_relay(
                    shared_dir=args._omni_api_server_shared_dir,
                    count=api_server_count,
                    index=int(client_config["client_index"]),
                    warmup_done=app.state.duplex_warmup_done,
                    capacity=engine_client.engine.duplex_admission_capacity,
                    handle=app.state.openai_serving_duplex.handle_realtime_session,
                )
            )

        warmup_task: asyncio.Task | None = None
        if warmup_kind is not None:
            # Scheduled before serve_http (which may not return until shutdown).
            # One frontend retries a self-connect; multiple frontends warm
            # their owned replica groups through the local engine.
            warmup_task = asyncio.create_task(_warmup_duplex_realtime(app, args, duplex_warmup_frames))

        if getattr(app.state, "openai_serving_realtime_robot", None) is not None:
            from vllm_omni.protocol.numpy_msgpack import MAX_PAYLOAD_BYTES

            uvicorn_kwargs.setdefault("ws_max_size", MAX_PAYLOAD_BYTES)
        if isinstance(engine_client, DuplexOmni):
            uvicorn_kwargs.setdefault("ws_per_message_deflate", False)

        shutdown_task = await serve_http(
            _TimestampMiddleware(app),
            sock=sock,
            enable_ssl_refresh=args.enable_ssl_refresh,
            host=args.host,
            port=args.port,
            log_level=args.uvicorn_log_level,
            # NOTE: When the 'disable_uvicorn_access_log' value is True,
            # no access log will be output.
            access_log=not args.disable_uvicorn_access_log,
            timeout_keep_alive=envs.VLLM_HTTP_TIMEOUT_KEEP_ALIVE,
            ssl_keyfile=args.ssl_keyfile,
            ssl_certfile=args.ssl_certfile,
            ssl_ca_certs=args.ssl_ca_certs,
            ssl_cert_reqs=args.ssl_cert_reqs,
            ssl_ciphers=args.ssl_ciphers,
            h11_max_incomplete_event_size=args.h11_max_incomplete_event_size,
            h11_max_header_count=args.h11_max_header_count,
            **uvicorn_kwargs,
        )

        try:
            await shutdown_task
        finally:
            if warmup_task is not None:
                warmup_task.cancel()
            state = getattr(app, "state", None)
            serving_video = getattr(state, "openai_serving_video", None) if state is not None else None
            if serving_video is not None:
                serving_video.shutdown()
            serving_speech = getattr(state, "openai_serving_speech", None) if state is not None else None
            if serving_speech is not None:
                serving_speech.shutdown()
            serving_transcription = getattr(state, "openai_serving_transcription", None)
            if serving_transcription is not None:
                serving_transcription.shutdown()


@asynccontextmanager
async def build_async_omni(
    args: TrackingNamespace,
    *,
    disable_frontend_multiprocessing: bool | None = None,
    client_config: OmniClientConfig | None = None,
) -> AsyncIterator[EngineClient]:
    """Build an AsyncOmni instance from command-line arguments.

    Creates an async context manager that yields an AsyncOmni instance
    configured from the provided arguments. Handles forkserver setup if
    needed and ensures proper cleanup on exit.

    Args:
        args: Parsed command-line arguments containing model and configuration
        disable_frontend_multiprocessing: Optional flag to disable frontend
            multiprocessing
        client_config: Optional client configuration dictionary

    Yields:
        EngineClient instance (AsyncOmni) ready for use
    """
    if os.getenv("VLLM_WORKER_MULTIPROC_METHOD") == "forkserver":
        # The executor is expected to be mp.
        # Pre-import heavy modules in the forkserver process
        logger.debug("Setup forkserver with pre-imports")
        multiprocessing.set_start_method("forkserver")
        multiprocessing.set_forkserver_preload(["vllm.v1.engine.async_llm"])
        forkserver.ensure_running()
        logger.debug("Forkserver setup complete!")

    async with AsyncExitStack() as stack:
        async_omni = await stack.enter_async_context(
            build_async_omni_from_stage_config(
                args,
                disable_frontend_multiprocessing=bool(disable_frontend_multiprocessing),
                client_config=client_config,
            )
        )
        yield async_omni


def _should_serve_duplex(model: str, kwargs: dict[str, Any]) -> bool:
    """Select the serving engine without changing the model's duplex capability."""
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.config.stage_config import _DEPLOY_DIR, resolve_deploy_yaml

    pipeline_config = StageConfigFactory.get_pipeline_config(
        model=model,
        trust_remote_code=bool(kwargs.get("trust_remote_code")),
        deploy_config_path=kwargs.get("deploy_config"),
        revision=kwargs.get("revision"),
    )
    if pipeline_config is None or not getattr(pipeline_config, "duplex_plugin", None):
        return False

    deploy_path = kwargs.get("deploy_config")
    if deploy_path is None:
        if pipeline_config.default_deploy_config_name is None:
            raise ValueError("A duplex-capable model requires a deploy config with session_mode: turn or duplex")
        deploy_path = _DEPLOY_DIR / pipeline_config.default_deploy_config_name
    else:
        deploy_path = Path(deploy_path)
        if not deploy_path.exists() and deploy_path.parent == Path("."):
            deploy_path = _DEPLOY_DIR / deploy_path

    # Resolve base_config too, so the API and stage workers use the same mode.
    session_mode = resolve_deploy_yaml(deploy_path).get(
        "session_mode", getattr(pipeline_config, "default_session_mode", None)
    )
    if session_mode not in ("turn", "duplex"):
        raise ValueError("A duplex-capable model requires session_mode: turn or duplex in its deploy config")
    return session_mode == "duplex"


@asynccontextmanager
async def build_async_omni_from_stage_config(
    args: TrackingNamespace,
    *,
    disable_frontend_multiprocessing: bool = False,
    client_config: OmniClientConfig | None = None,
) -> AsyncIterator[EngineClient]:
    """Create AsyncOmni from stage configuration.

    Creates an AsyncOmni instance either in-process or using multiprocess
    RPC. Loads stage configurations from the model or from a specified path.

    Args:
        args: Parsed command-line arguments containing model and stage configs
        disable_frontend_multiprocessing: Flag to disable frontend multiprocessing
            for compatibility with existing CLI options
        client_config: Optional client configuration dictionary

    Yields:
        EngineClient instance (AsyncOmni) ready for use

    Note:
        Stage configurations are loaded from ``args.deploy_config`` when provided,
        otherwise from the model's default configuration.
    """

    if disable_frontend_multiprocessing:
        logger.warning("Ignoring --disable-frontend-multiprocessing for AsyncOmni runtime.")

    async_omni: EngineClient | None = None

    # Pre-load the model config so HuggingFace registers `transformers_modules`
    # in this process — only when the user has explicitly opted in via
    # `--trust-remote-code`. Stage workers consume the same flag through their
    # deploy config, but the API server process also needs the dynamic modules
    # for ZMQ pickle deserialization of stage outputs that reference them
    # (e.g. trust_remote_code models like MiniCPM-o).
    if getattr(args, "trust_remote_code", False) and getattr(args, "model", None):
        try:
            import os

            from transformers import AutoConfig

            # Hide GPUs so the custom config code doesn't allocate CUDA memory.
            saved = os.environ.get("CUDA_VISIBLE_DEVICES")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            try:
                AutoConfig.from_pretrained(args.model, trust_remote_code=True, revision=getattr(args, "revision", None))
            finally:
                if saved is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = saved
                else:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        except Exception as e:
            logger.debug("Pre-loading transformers_modules failed: %s", e)

    try:
        kwargs = args.get_explicit_kwargs_dict()
        # This controls only the API-process WebSocket and is not an AsyncOmni option.
        kwargs.pop("robot_openpi_idle_timeout", None)
        kwargs.pop("idle_sleep_timeout", None)
        kwargs.pop("duplex_capacity_routing", None)
        model = kwargs.pop("model", None) or args.model
        if args.disable_log_stats:
            kwargs["log_stats"] = False
        else:
            kwargs.setdefault("log_stats", True)
        if client_config is not None:
            kwargs["client_config"] = client_config
        backend_as_process = kwargs.pop("duplex_engine_backend_as_process", False)
        if _should_serve_duplex(model, kwargs):
            if backend_as_process:
                kwargs["duplex_engine_backend_as_process"] = True
            async_omni = DuplexOmni(model=model, **kwargs)
        else:
            if backend_as_process:
                raise ValueError("--duplex-engine-backend-as-process requires a session_mode: duplex deployment")
            async_omni = AsyncOmni(model=model, **kwargs)

        # # Don't keep the dummy data in memory
        # await async_llm.reset_mm_cache()

        yield async_omni
    finally:
        if async_omni:
            if isinstance(async_omni, DuplexOmni) and backend_as_process:
                await async_omni.aclose()
            else:
                async_omni.shutdown()


async def _init_duplex_app_state(
    engine_client: DuplexOmni,
    state: State,
    args: Namespace,
    base_model_paths: list[BaseModelPath],
    vllm_config: Any,
    request_logger: RequestLogger | None,
) -> None:
    """Minimal app state for a duplex server: only the surfaces a duplex session backs."""
    state.vllm_config = vllm_config
    state.diffusion_engine = None
    if engine_client.session_only:
        state.openai_serving_models = openai_models_serving.SessionServingModels(base_model_paths)
    else:
        state.openai_serving_models = OpenAIServingModels(
            engine_client=engine_client,  # type: ignore[arg-type]
            base_model_paths=base_model_paths,
            lora_modules=None,
        )
    state.serving_tokenization = None
    state.serving_tokens = None
    # Replaced by the chat init below when the model serves chat.
    state.online_renderer = None
    state.online_derenderer = None
    for attribute in (
        "openai_serving_chat_batch",
        "openai_serving_completion",
        "openai_serving_responses",
        "openai_serving_embedding",
        "openai_serving_pooling",
        "openai_serving_classification",
        "openai_serving_scores",
        "openai_serving_transcription",
        "openai_serving_translation",
        "openai_serving_speech",
        "openai_serving_audio_generate",
        "openai_serving_video",
        "openai_streaming_speech",
        "openai_streaming_video",
        "openai_streaming_video_output",
        "openai_serving_realtime_robot",
        "anthropic_serving_messages",
        "run_serving",
    ):
        setattr(state, attribute, None)
    state.openai_serving_duplex = OmniDuplexSessionHandler(duplex_omni=engine_client)
    # One engine, both surfaces. ``DuplexOmni`` extends ``AsyncOmni``, so the
    # ordinary chat service runs on it unchanged: a chat request is a turn-based
    # request on the same pipeline, not a session, and costs no admission slot.
    state.openai_serving_chat = await _init_duplex_chat(engine_client, state, args, request_logger)
    state.enable_server_load_tracking = getattr(args, "enable_server_load_tracking", False)
    state.server_load_metrics = 0
    if engine_client.engine.duplex_frontend_group_count == 0:
        logger.warning("Duplex sessions unavailable on this frontend: no complete replica group survived startup")
    elif state.openai_serving_chat is not None:
        logger.info(
            "Duplex mode: serving %s over /v1/realtime?duplex=1 and /v1/chat/completions",
            engine_client.model,
        )
    else:
        logger.info(
            "Duplex mode: serving %s over /v1/realtime?duplex=1 only "
            "(/v1/chat/completions unavailable: the model does not declare supports_chat_completions)",
            engine_client.model,
        )


async def _init_duplex_chat(
    engine_client: DuplexOmni,
    state: State,
    args: Namespace,
    request_logger: RequestLogger | None,
) -> OmniOpenAIServingChat | None:
    """The ordinary chat service, on a duplex engine, when the model allows it.

    Gated on ``DuplexCapabilities.supports_chat_completions`` so the decision
    stays the model's: a duplex model that should not answer chat requests says
    so in its plugin, and the route reports "not available" rather than
    answering badly. ``endpoint_restrictions`` remains the per-deployment
    opt-out on top of this.
    """
    if engine_client.session_only or not engine_client.duplex_capabilities.supports_chat_completions:
        return None
    supported_tasks: set[str] = {"generate"}
    if hasattr(engine_client, "get_supported_tasks"):
        supported_tasks = set(await engine_client.get_supported_tasks())
    if "generate" not in supported_tasks:
        return None

    resolved_chat_template = await _resolve_chat_template(engine_client, args)
    _apply_renderer_chat_template_config(
        engine_client,
        _build_chat_template_config(args, resolved_chat_template),
        trust_request_mm_kwargs=getattr(args, "trust_request_mm_kwargs", False),
    )
    _init_chat_services(
        engine_client, state, args, request_logger, resolved_chat_template, enable_chat=True, enable_batch=False
    )
    return state.openai_serving_chat


async def _resolve_chat_template(engine_client: EngineClient, args: Namespace) -> str | None:
    resolved_chat_template = load_chat_template(args.chat_template)
    if resolved_chat_template is None:
        # Reuse the selected topology, including deploy-config overrides.
        pipeline = getattr(getattr(engine_client, "engine", None), "pipeline_config", None)
        resolved_chat_template = getattr(pipeline, "chat_template", None)
    if resolved_chat_template is None:
        try:
            tokenizer = await engine_client.get_tokenizer()
        except Exception as exc:
            logger.debug("Could not inspect tokenizer chat_template before serving init: %s", exc)
            tokenizer = None
        if tokenizer is None or getattr(tokenizer, "chat_template", None) is None:
            resolved_chat_template = _load_model_chat_template_json(args.model)
    return resolved_chat_template


def _build_chat_template_config(args: Namespace, resolved_chat_template: str | None) -> ChatTemplateConfig:
    """Startup chat-template settings.

    Upstream moved these off the serving constructors and onto the renderer's
    ``ChatTemplateConfig`` (``BaseRenderer.set_chat_template_config``).
    """
    return ChatTemplateConfig(
        chat_template=resolved_chat_template,
        chat_template_content_format=args.chat_template_content_format,
        trust_request_chat_template=args.trust_request_chat_template,
        default_chat_template_kwargs=resolve_default_chat_template_kwargs(args),
        reasoning_effort_map=getattr(args, "reasoning_effort_map", None),
    )


def _apply_renderer_chat_template_config(
    engine_client: EngineClient,
    chat_template_config: ChatTemplateConfig,
    *,
    trust_request_mm_kwargs: bool = False,
) -> None:
    """Publish the startup chat-template settings and MM policy on omni's renderers.

    The frontend renderer owns the defaults upstream applies; omni also renders
    through a per-stage renderer when a request enters at a later stage, so the
    same settings are applied to those as well.
    """
    renderers: list[object] = []
    frontend_renderer = getattr(engine_client, "renderer", None)
    if frontend_renderer is not None:
        renderers.append(frontend_renderer)
    get_stage_renderer = getattr(engine_client, "get_stage_renderer", None)
    if callable(get_stage_renderer):
        num_stages = int(getattr(engine_client, "num_stages", 0) or 0)
        for stage_id in range(num_stages):
            try:
                stage_renderer = get_stage_renderer(stage_id)
            except (KeyError, IndexError, AttributeError):
                logger.debug("Could not resolve renderer for stage %s", stage_id, exc_info=True)
                continue
            if stage_renderer is not None and not any(stage_renderer is known for known in renderers):
                renderers.append(stage_renderer)

    mm_request_policy = MultiModalRequestPolicy(trust_request_mm_kwargs=trust_request_mm_kwargs)
    for renderer in renderers:
        set_chat_template_config = getattr(renderer, "set_chat_template_config", None)
        if callable(set_chat_template_config):
            set_chat_template_config(chat_template_config)
        set_mm_request_policy = getattr(renderer, "set_mm_request_policy", None)
        if callable(set_mm_request_policy):
            set_mm_request_policy(mm_request_policy)


def _init_chat_services(
    engine_client: EngineClient,
    state: State,
    args: Namespace,
    request_logger: RequestLogger | None,
    resolved_chat_template: str | None,
    *,
    enable_chat: bool,
    enable_batch: bool,
) -> None:
    """Share chat setup while callers retain capability and endpoint gating."""
    # Serving classes cache system_fingerprint at init. Match upstream
    # init_generate_state: configure the mode before those constructors run.
    set_default_fingerprint_mode(
        getattr(args, "fingerprint_mode", "full"),
        getattr(args, "fingerprint_value", None),
    )
    # Pin CLI fields. getattr keeps test namespaces that predate these flags
    # on the same disabled defaults the upstream constructors use.
    tool_strict_level = getattr(args, "tool_strict_level", None)
    reasoning_parser = args.structured_outputs_config.reasoning_parser
    # Upstream moved the startup chat-template settings onto the renderer's
    # ChatTemplateConfig (applied in init_app_state), so the renderers and the
    # serving constructors no longer take them.
    renderer_kwargs = dict(
        model_config=engine_client.model_config,
        renderer=engine_client.renderer,
        request_logger=request_logger,
        enable_auto_tools=args.enable_auto_tool_choice,
        exclude_tools_when_tool_choice_none=args.exclude_tools_when_tool_choice_none,
        tool_parser=args.tool_call_parser,
        tool_strict_level=tool_strict_level,
        reasoning_parser=reasoning_parser,
        log_error_stack=args.log_error_stack,
    )
    state.online_renderer = OnlineRenderer(
        **renderer_kwargs,
        enable_prompt_token_ids=getattr(args, "enable_prompt_token_ids", False),
    )
    state.online_derenderer = OnlineDerenderer(
        **renderer_kwargs,
        response_role=args.response_role,
        return_tokens_as_token_ids=args.return_tokens_as_token_ids,
    )
    chat_kwargs = dict(
        engine_client=engine_client,
        models=state.openai_serving_models,
        response_role=args.response_role,
        online_renderer=state.online_renderer,
        request_logger=request_logger,
        return_tokens_as_token_ids=args.return_tokens_as_token_ids,
        enable_auto_tools=args.enable_auto_tool_choice,
        exclude_tools_when_tool_choice_none=args.exclude_tools_when_tool_choice_none,
        tool_parser=args.tool_call_parser,
        tool_strict_level=tool_strict_level,
        reasoning_parser=reasoning_parser,
        enable_prompt_tokens_details=args.enable_prompt_tokens_details,
        enable_force_include_usage=args.enable_force_include_usage,
        enable_log_outputs=args.enable_log_outputs,
        enable_log_deltas=args.enable_log_deltas,
        enable_per_request_metrics=getattr(args, "enable_per_request_metrics", False),
    )
    state.openai_serving_chat = OmniOpenAIServingChat(**chat_kwargs) if enable_chat else None
    state.openai_serving_chat_batch = (
        OmniOpenAIServingChatBatch(**chat_kwargs) if enable_chat and enable_batch else None
    )
    # Warm up template processing, not model inference, before serving requests.
    state.online_renderer.warmup()


class _UnsupportedAnthropicMessages:
    """Reject Anthropic Messages API calls on servers without an LLM stage.

    Upstream's router only falls back to ``serving_tokenization`` when the
    handler is ``None``; pure-diffusion servers do not have one, so provide a
    handler that returns a 501 ``ErrorResponse`` instead of failing with
    ``AttributeError``. Returning the error (rather than raising) also keeps the
    router from logging a traceback for every unsupported request.
    """

    _UNSUPPORTED_MESSAGE = "The Anthropic Messages API is not supported by diffusion-only models"

    @classmethod
    def _unsupported(cls) -> ErrorResponse:
        return create_error_response(NotImplementedError(cls._UNSUPPORTED_MESSAGE))

    async def create_messages(self, request: Any, raw_request: Any) -> ErrorResponse:
        return self._unsupported()

    async def count_tokens(self, request: Any, raw_request: Any) -> ErrorResponse:
        return self._unsupported()


async def omni_init_app_state(
    engine_client: EngineClient,
    state: State,
    args: Namespace,
) -> None:
    """Initialize the FastAPI application state for omni API server.

    Sets up the application state with model information, request logger,
    and other server configuration needed for handling API requests.
    Automatically detects pure diffusion mode (single diffusion stage) and
    handles it appropriately.

    Args:
        engine_client: Engine client instance (AsyncOmni)
        state: FastAPI application state object to initialize
        args: Parsed command-line arguments
    """
    # AsyncOmni already exposes the selected deploy path, including the model's
    # default YAML. Reuse the loader for base_config inheritance; API-only cache
    # settings need not be carried through the engine or stage configurations.
    deploy_path = getattr(engine_client, "config_path", None)
    speech_cache_config = load_deploy_config(deploy_path).speech_cache if deploy_path else SpeechCacheConfig()

    # Get vllm_config from engine_client (following 0.14.0 pattern)
    vllm_config = await openai_app_state._get_vllm_config(engine_client)

    # Detect if it's Diffusion mode (every stage is a diffusion stage). This
    # covers both single-stage diffusion and multi-stage diffusion pipelines
    # such as the Wan Encode/Generation (EG) (text_encode + dit) disaggregation,
    # which must use the diffusion serving path (no vllm_config) rather than the
    # LLM/multi-stage path.
    is_pure_diffusion = False
    if hasattr(engine_client, "stage_configs") and engine_client.stage_configs:
        stage_configs = engine_client.stage_configs
        if all(get_stage_type(sc) == "diffusion" for sc in stage_configs):
            is_pure_diffusion = True
            logger.info("Detected diffusion mode (%d diffusion stage(s))", len(stage_configs))

    supported_tasks: set[str] = {"generate"}
    if hasattr(engine_client, "get_supported_tasks"):
        supported_tasks = set(await engine_client.get_supported_tasks())
    state.supported_tasks = frozenset(supported_tasks)
    logger.info("Supported tasks: %s", supported_tasks)

    if args.served_model_name is not None:
        served_model_names = args.served_model_name
    else:
        served_model_names = [args.model]

    if args.enable_log_requests:
        request_logger = RequestLogger(max_log_len=args.max_log_len)
    else:
        request_logger = None

    base_model_paths = [BaseModelPath(name=name, model_path=args.model) for name in served_model_names]
    state.openai_realtime_handler = TurnRealtimeHandler.from_engine_client(engine_client)
    state.engine_client = engine_client
    state.log_stats = not args.disable_log_stats
    state.args = args
    state.live_session_config = None
    state.live_session_deploy_config = None

    # For omni models
    state.stage_configs = engine_client.stage_configs if hasattr(engine_client, "stage_configs") else None
    model_name = served_model_names[0] if served_model_names else args.model
    state.run_serving = ServingRun(engine_client)

    # Initialize the API surface for the selected engine, not just the model.
    if isinstance(engine_client, DuplexOmni):
        await _init_duplex_app_state(engine_client, state, args, base_model_paths, vllm_config, request_logger)
        return

    # Pure Diffusion mode: use simplified initialization logic
    if is_pure_diffusion:
        state.vllm_config = None
        state.diffusion_engine = engine_client
        state.openai_serving_models = openai_models_serving._DiffusionServingModels(base_model_paths)
        # OMNI: tokenization endpoints are not supported in pure diffusion mode.
        state.serving_tokenization = None
        # OMNI: the Anthropic Messages API is LLM-only; reject it with a clear
        # 501 instead of leaving the state key missing (the router otherwise
        # falls back to the None tokenization handler).
        state.anthropic_serving_messages = _UnsupportedAnthropicMessages()

        # Image models also serve chat requests that return generated images.
        enable_chat = bool(supported_tasks & {"generate", "x2i"})
        state.openai_serving_chat = (
            OmniOpenAIServingChat.for_diffusion(
                diffusion_engine=engine_client,  # type: ignore
                model_name=model_name,
                enable_force_include_usage=args.enable_force_include_usage,
            )
            if enable_chat
            else None
        )

        state.openai_serving_chat_batch = (
            OmniOpenAIServingChatBatch.for_diffusion(
                diffusion_engine=engine_client,  # type: ignore
                model_name=model_name,
            )
            if enable_chat
            else None
        )

        state.openai_serving_audio_generate = (
            OmniOpenAIServingAudioGenerate.for_diffusion(
                engine_client, state.openai_serving_models, request_logger=request_logger, model_name=model_name
            )
            if "audio_generate" in supported_tasks
            else None
        )

        # video related
        diffusion_stage_configs = engine_client.stage_configs if hasattr(engine_client, "stage_configs") else None
        state.openai_serving_video = (
            OmniOpenAIServingVideo.for_diffusion(
                diffusion_engine=engine_client,  # type: ignore
                model_name=model_name,
                stage_configs=diffusion_stage_configs,
            )
            if "x2v" in supported_tasks
            else None
        )
        state.openai_streaming_video_output = (
            OmniStreamingVideoOutputHandler(
                engine_client=engine_client,
                model_name=model_name,
                stage_configs=diffusion_stage_configs,
                proxy_spec=live_proxy_spec(engine_client, diffusion_stage_configs),
                allowed_local_media_path=getattr(args, "allowed_local_media_path", "") or "",
            )
            if "x2v" in supported_tasks
            else None
        )
        state.openai_serving_speech = (
            OmniOpenAIServingSpeech.for_diffusion(
                diffusion_engine=engine_client,
                model_name=model_name,
                served_model_names=served_model_names,
                stage_configs=diffusion_stage_configs,
                speech_cache_config=speech_cache_config,
                allowed_local_media_path=getattr(args, "allowed_local_media_path", ""),
                allowed_media_domains=getattr(args, "allowed_media_domains", None),
                request_logger=request_logger,
            )
            if "speech" in supported_tasks
            else None
        )
        state.openai_serving_duplex = None
        state.openai_streaming_speech = None
        state.openai_streaming_video = None
        state.openai_serving_realtime_robot = ServingRealtimeRobotOpenPI.create_policy_server(
            engine_client=engine_client,
            model_name=model_name,
        )
        if state.openai_serving_realtime_robot is not None:
            state.rl_rollout_serving = ServingRLRollout(state.openai_serving_realtime_robot)
        else:
            state.rl_rollout_serving = None

        state.enable_server_load_tracking = getattr(args, "enable_server_load_tracking", False)
        state.server_load_metrics = 0
        logger.info("Pure diffusion API server initialized for model: %s", model_name)
        return

    # LLM or multi-stage mode: use standard initialization logic
    if vllm_config is None:
        # Try to get vllm_config from engine_client
        vllm_config = await openai_app_state._get_vllm_config(engine_client)
        if vllm_config is None:
            logger.warning("vllm_config is None, some features may not work correctly")

    state.vllm_config = vllm_config

    resolved_chat_template = await _resolve_chat_template(engine_client, args)
    tool_strict_level = getattr(args, "tool_strict_level", None)

    # Upstream moved the startup chat-template settings off the serving
    # constructors and onto the renderer (``set_chat_template_config``), and
    # the MM request policy onto ``set_mm_request_policy``.
    chat_template_config = _build_chat_template_config(args, resolved_chat_template)
    _apply_renderer_chat_template_config(
        engine_client,
        chat_template_config,
        trust_request_mm_kwargs=getattr(args, "trust_request_mm_kwargs", False),
    )

    if args.tool_server == "demo":
        tool_server: ToolServer | None = DemoToolServer()
        assert isinstance(tool_server, DemoToolServer)
        await tool_server.init_and_validate()
    elif args.tool_server:
        tool_server = MCPToolServer()
        await tool_server.add_tool_server(args.tool_server)
    else:
        tool_server = None

    # Merge default_mm_loras into the static lora_modules
    default_mm_loras = (
        vllm_config.lora_config.default_mm_loras
        if vllm_config is not None and vllm_config.lora_config is not None
        else {}
    )
    lora_modules = process_lora_modules(args.lora_modules, default_mm_loras)

    # Ensure `input_processor` and `model_config` exist on the engine client
    # for OpenAIServingModels compatibility.
    #
    # vLLM 0.20 dropped the `io_processor` kwarg from OpenAIServingRender and
    # neither `vllm.entrypoints.openai.*` nor `vllm.entrypoints.serve.*` reads
    # `engine_client.io_processor` anymore, so we no longer need to back-fill
    # it here. AsyncOmni still sets `self.io_processor` in its own __init__
    # for any vllm-omni internal callers that rely on it.
    if (
        not hasattr(engine_client, "input_processor")
        or engine_client.input_processor is None
        or not hasattr(engine_client, "model_config")
        or engine_client.model_config is None
    ):
        if vllm_config is not None:
            try:
                from vllm.v1.engine.input_processor import InputProcessor

                tokenizer = await engine_client.get_tokenizer()
                if tokenizer is not None:
                    if not hasattr(engine_client, "input_processor") or engine_client.input_processor is None:
                        engine_client.input_processor = InputProcessor(
                            vllm_config=vllm_config,
                        )
                        logger.info("Initialized input_processor for AsyncOmni")

                    if not hasattr(engine_client, "model_config") or engine_client.model_config is None:
                        engine_client.model_config = vllm_config.model_config
                        logger.info("Initialized model_config for AsyncOmni")
                else:
                    logger.warning("Cannot initialize processors: tokenizer is None. OpenAIServingModels may fail.")
            except Exception as e:
                logger.warning(
                    "Failed to initialize processors for AsyncOmni: %s. OpenAIServingModels may fail.",
                    e,
                )
        else:
            logger.warning("Cannot initialize processors: vllm_config is None. OpenAIServingModels may fail.")

    state.openai_serving_models = OpenAIServingModels(
        engine_client=engine_client,
        base_model_paths=base_model_paths,
        lora_modules=lora_modules,
    )
    await state.openai_serving_models.init_static_loras()
    init_live_app_state(engine_client, state)

    _init_chat_services(
        engine_client,
        state,
        args,
        request_logger,
        resolved_chat_template,
        # Both multi-stage Images APIs delegate to the chat service.
        enable_chat=bool(supported_tasks & {"generate", "x2i"}),
        enable_batch=True,
    )

    state.openai_serving_responses = (
        OpenAIServingResponses(
            engine_client,
            state.openai_serving_models,
            state.online_renderer,
            request_logger=request_logger,
            return_tokens_as_token_ids=args.return_tokens_as_token_ids,
            enable_auto_tools=args.enable_auto_tool_choice,
            tool_parser=args.tool_call_parser,
            tool_strict_level=tool_strict_level,
            tool_server=tool_server,
            reasoning_parser=args.structured_outputs_config.reasoning_parser,
            enable_prompt_tokens_details=args.enable_prompt_tokens_details,
            enable_force_include_usage=args.enable_force_include_usage,
            enable_per_request_metrics=getattr(args, "enable_per_request_metrics", False),
            enable_log_outputs=args.enable_log_outputs,
        )
        if "generate" in supported_tasks
        else None
    )

    state.openai_serving_completion = (
        OpenAIServingCompletion(
            engine_client,
            state.openai_serving_models,
            online_renderer=state.online_renderer,
            request_logger=request_logger,
            return_tokens_as_token_ids=args.return_tokens_as_token_ids,
            enable_prompt_tokens_details=args.enable_prompt_tokens_details,
            enable_force_include_usage=args.enable_force_include_usage,
            enable_log_outputs=args.enable_log_outputs,
            enable_log_deltas=getattr(args, "enable_log_deltas", True),
            enable_per_request_metrics=getattr(args, "enable_per_request_metrics", False),
        )
        if "generate" in supported_tasks
        else None
    )
    state.openai_serving_pooling = (
        ServingPooling(
            engine_client,
            state.openai_serving_models,
            supported_tasks=tuple(supported_tasks),
            request_logger=request_logger,
            chat_template_config=chat_template_config,
        )
        if any(task in POOLING_TASKS for task in supported_tasks)
        else None
    )
    state.openai_serving_embedding = (
        OpenAIServingEmbedding(
            engine_client,
            state.openai_serving_models,
            request_logger=request_logger,
            chat_template_config=chat_template_config,
        )
        if "embed" in supported_tasks
        else None
    )
    state.openai_serving_classification = (
        ServingClassification(
            engine_client,
            state.openai_serving_models,
            request_logger=request_logger,
            chat_template_config=chat_template_config,
        )
        if "classify" in supported_tasks
        else None
    )
    state.openai_serving_scores = (
        ServingScores(
            engine_client,
            state.openai_serving_models,
            supported_tasks=tuple(supported_tasks),
            request_logger=request_logger,
            chat_template_config=chat_template_config,
            log_error_stack=args.log_error_stack,
        )
        if any(t in supported_tasks for t in ("embed", "score", "token_embed"))
        else None
    )
    state.serving_tokenization = ServingTokenization(
        state.openai_serving_models,
        state.online_renderer,
        request_logger=request_logger,
        max_tokenize_tokens=getattr(args, "max_tokenize_tokens", None),
    )
    from vllm_omni.entrypoints.openai.realtime.adapters.hy_simulmt import is_hy_simulmt_model

    state.openai_serving_transcription = (
        OpenAIServingTranscription(
            engine_client,
            state.openai_serving_models,
            request_logger=request_logger,
            enable_force_include_usage=args.enable_force_include_usage,
        )
        if "transcription" in supported_tasks or is_hy_simulmt_model(engine_client.model_config)
        else None
    )
    state.openai_serving_translation = (
        OpenAIServingTranslation(
            engine_client,
            state.openai_serving_models,
            request_logger=request_logger,
            enable_force_include_usage=args.enable_force_include_usage,
        )
        if "transcription" in supported_tasks
        else None
    )
    state.anthropic_serving_messages = (
        AnthropicServingMessages(
            engine_client,
            state.openai_serving_models,
            args.response_role,
            online_renderer=state.online_renderer,
            request_logger=request_logger,
            return_tokens_as_token_ids=args.return_tokens_as_token_ids,
            enable_auto_tools=args.enable_auto_tool_choice,
            tool_parser=args.tool_call_parser,
            tool_strict_level=tool_strict_level,
            reasoning_parser=args.structured_outputs_config.reasoning_parser,
            enable_prompt_tokens_details=args.enable_prompt_tokens_details,
            enable_force_include_usage=args.enable_force_include_usage,
            enable_log_outputs=getattr(args, "enable_log_outputs", False),
            enable_log_deltas=getattr(args, "enable_log_deltas", True),
            disabled_thinking_effort=getattr(args, "anthropic_disabled_thinking_effort", "auto"),
            max_tokenize_tokens=getattr(args, "max_tokenize_tokens", None),
        )
        if "generate" in supported_tasks
        else None
    )
    state.serving_tokens = (
        ServingTokens(
            engine_client,
            state.openai_serving_models,
            state.online_renderer,
            online_derenderer=state.online_derenderer,
            request_logger=request_logger,
            return_tokens_as_token_ids=args.return_tokens_as_token_ids,
            enable_prompt_tokens_details=args.enable_prompt_tokens_details,
            enable_log_outputs=args.enable_log_outputs,
            force_no_detokenize=args.tokens_only,
        )
        if "generate" in supported_tasks
        else None
    )

    state.openai_serving_speech = (
        OmniOpenAIServingSpeech(
            engine_client,
            state.openai_serving_models,
            request_logger=request_logger,
            model_name=model_name,
            speech_cache_config=speech_cache_config,
            api_server_shared_dir=getattr(args, "_omni_api_server_shared_dir", None),
            forced_aligner_enabled=build_forced_aligner_config(
                getattr(args, "forced_aligner", None),
                getattr(args, "forced_aligner_config", None),
            )
            is not None,
        )
        if "speech" in supported_tasks
        else None
    )

    has_ming3_chat = (
        state.openai_serving_chat is not None
        and getattr(state.openai_serving_chat, "_has_ming3_talker_stage", lambda: False)()
    )
    speech_service = state.openai_serving_speech
    if speech_service is not None and (has_ming3_chat or speech_service._tts_model_type == "ming3_audio_tts"):
        from vllm_omni.entrypoints.openai.ming3_voices import register_model_voice_presets

        await register_model_voice_presets(
            speech_service,
            args.model,
            revision=getattr(args, "revision", None),
            cache_dir=getattr(args, "download_dir", None),
        )
        if has_ming3_chat and state.openai_serving_chat is not None:
            state.openai_serving_chat._ming3_speech_service = state.openai_serving_speech

    # Warm up speech pipeline (CUDA Graph capture, torch.compile) so the first
    # real user request is fast instead of paying a 100s compilation tax.
    if state.openai_serving_speech is not None:
        await state.openai_serving_speech.warmup()

    state.openai_serving_audio_generate = (
        OmniOpenAIServingAudioGenerate(
            engine_client, state.openai_serving_models, request_logger=request_logger, model_name=model_name
        )
        if "audio_generate" in supported_tasks
        else None
    )

    state.openai_streaming_speech = (
        OmniStreamingSpeechHandler(
            speech_service=state.openai_serving_speech,
        )
        if state.openai_serving_speech is not None
        else None
    )
    state.openai_streaming_video = (
        create_streaming_video_handler(
            chat_service=state.openai_serving_chat,
            engine_client=engine_client,
        )
        if state.openai_serving_chat is not None
        else None
    )
    state.openai_serving_duplex = None
    state.openai_serving_video = (
        OmniOpenAIServingVideo(
            engine_client,
            model_name=served_model_names[0] if served_model_names else None,
            stage_configs=state.stage_configs,
            allowed_local_media_path=getattr(args, "allowed_local_media_path", "") or "",
        )
        if "x2v" in supported_tasks
        else None
    )
    # Policies whose first stage is autoregressive (for example reasoning before
    # acting) serve OpenPI too; this is None without policy_server_config.
    state.openai_serving_realtime_robot = ServingRealtimeRobotOpenPI.create_policy_server(
        engine_client=engine_client,
        model_name=model_name,
    )
    state.rl_rollout_serving = None

    state.enable_server_load_tracking = args.enable_server_load_tracking
    state.server_load_metrics = 0


def _resolve_api_server_count(args: Namespace, client_config: OmniClientConfig | None) -> int:
    """Resolve frontend topology once, from the launcher's client configuration."""
    requested = getattr(args, "api_server_count", None)
    actual = 1 if client_config is None else client_config.get("client_count")
    if type(actual) is not int or actual < 1:
        raise ValueError("API client configuration requires a positive integer client_count")
    if requested is not None and (type(requested) is not int or requested < 1 or requested != actual):
        raise ValueError("API server count does not match the frontend launch configuration")
    return actual


router.include_router(chat_router)
router.include_router(speech_router)


@router.websocket("/v1/video/chat/stream")
async def streaming_video_chat(websocket: WebSocket):
    """WebSocket endpoint for streaming video input chat."""
    handler = getattr(websocket.app.state, "openai_streaming_video", None)
    if handler is None:
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "error",
                "message": "Streaming video chat is not available",
            }
        )
        await websocket.close()
        return
    await handler.handle_session(websocket)


@router.websocket("/v1/realtime/video")
async def streaming_video_output(websocket: WebSocket):
    """WebSocket endpoint for streaming generated video output chunks."""
    handler = getattr(websocket.app.state, "openai_streaming_video_output", None)
    if handler is None:
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "error",
                "message": "Streaming video generation is not available",
            }
        )
        await websocket.close()
        return
    await handler.handle_session(websocket)


router.include_router(realtime_router)


@router.websocket("/v1/live/sessions")
async def live_sessions_websocket(websocket: WebSocket):
    """WebSocket endpoint for the OpenAI Live API (native full-duplex models)."""
    await serve_live_session(websocket)


@router.websocket("/v1/realtime/robot/openpi")
async def realtime_robot_openpi(websocket: WebSocket):
    """WebSocket endpoint for robot policy inference via OpenPI messages."""
    from vllm_omni.entrypoints.openpi.connection import (
        RobotRealtimeConnection,
    )

    serving = getattr(websocket.app.state, "openai_serving_realtime_robot", None)
    if serving is None:
        logger.warning(
            "Rejecting robot OpenPI WebSocket: policy serving is disabled. "
            "The diffusion stage must provide model_config.policy_server_config."
        )
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "error",
                "error": "Robot policy not available",
                "code": "unsupported",
            }
        )
        await websocket.close()
        return
    state_args = getattr(websocket.app.state, "args", None)
    configured_timeout = getattr(state_args, "robot_openpi_idle_timeout", 30.0)
    idle_timeout = None if configured_timeout == 0 else configured_timeout
    connection = RobotRealtimeConnection(websocket, serving, idle_timeout=idle_timeout)
    await connection.handle_connection()


@router.post("/v1/run", dependencies=[Depends(validate_json_request)])
@with_cancellation
@load_aware_call
async def run_stage(request: RunRequest, raw_request: Request):
    """Run one pipeline stage and return its encoded result; see `ServingRun`."""
    serving: ServingRun | None = raw_request.app.state.run_serving
    if serving is None:
        return _unsupported_api_response(raw_request, "Run API")
    request_id = f"run-{random_uuid()}"
    raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
    try:
        response = await serving.run(request, request_id=request_id)
    except WeightUpdateUnavailableError as exc:
        raise HTTPException(status_code=HTTPStatus.SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except OmniClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except ValueError as exc:
        # Includes stage_input payloads that fail to decode.
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
    return response.model_dump(exclude_none=True)


# RL Rollout serving (RFC #3747, P0)


def _rl_rollout_serving(request: Request) -> ServingRLRollout:
    serving = getattr(request.app.state, "rl_rollout_serving", None)
    if serving is None:
        raise HTTPException(status_code=501, detail="RL rollout serving not available for this model.")
    return serving


@router.post("/v1/realtime/sessions")
async def create_rollout_session(body: CreateSessionRequest, request: Request):
    serving = _rl_rollout_serving(request)
    try:
        return (await serving.create_session(body)).model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RolloutSessionCapacityError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/v1/realtime/sessions/{session_id}/step")
async def rollout_step(session_id: str, body: RolloutStepRequest, request: Request):
    serving = _rl_rollout_serving(request)
    response = await serving.step(session_id, body)
    if response.error is not None:
        status_code = None
        if response.error.code == "session_not_found":
            status_code = 404
        elif response.error.code == "session_closed":
            status_code = 410
        elif response.error.code in {"invalid_request", "step_already_committed", "step_out_of_order"}:
            status_code = 400
        if status_code is not None:
            return JSONResponse(content=response.model_dump(), status_code=status_code)
    return response.model_dump()


@router.post("/v1/realtime/sessions/{session_id}/reset")
async def reset_rollout_session(session_id: str, request: Request):
    serving = _rl_rollout_serving(request)
    try:
        return (await serving.reset_session(session_id)).model_dump()
    except RolloutSessionNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found.")
    except RolloutSessionClosedError:
        raise HTTPException(status_code=410, detail=f"Session {session_id!r} is closed.")


@router.post("/v1/realtime/sessions/{session_id}/close")
async def close_rollout_session(session_id: str, request: Request):
    serving = _rl_rollout_serving(request)
    try:
        await serving.close_session(session_id)
        return {"session_id": session_id, "closed": True}
    except RolloutSessionNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found.")
    except RolloutSessionClosedError:
        return {"session_id": session_id, "closed": True}


@router.get("/v1/realtime/sessions/{session_id}/status")
async def rollout_session_status(session_id: str, request: Request):
    serving = _rl_rollout_serving(request)
    try:
        return (await serving.get_status(session_id)).model_dump()
    except RolloutSessionNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found.")
    except RolloutSessionClosedError:
        raise HTTPException(status_code=410, detail=f"Session {session_id!r} is closed.")


# Health and Model endpoints for diffusion mode


@router.get("/health")
async def health(raw_request: Request) -> JSONResponse:
    """Health check endpoint that works for both LLM and diffusion modes.

    Returns 200 OK if the server is healthy, 503 if the engine is dead.
    Mirrors vLLM upstream's /health which catches EngineDeadError -> 503.
    """
    engine_client = getattr(raw_request.app.state, "engine_client", None) or getattr(
        raw_request.app.state, "diffusion_engine", None
    )
    if engine_client is None:
        return JSONResponse(
            content={"status": "unhealthy", "reason": "No engine initialized"},
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
        )

    try:
        await engine_client.check_health()
        return JSONResponse(content={"status": "healthy"})
    except EngineDeadError:
        return JSONResponse(
            content={"status": "unhealthy"},
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
        )


# Remove existing models endpoint if present (from vllm imports)
# to ensure our handler takes precedence
_remove_route_from_router(router, "/v1/models")


@router.get("/v1/models")
async def show_available_models(raw_request: Request) -> JSONResponse:
    """Show available models for both LLM and diffusion modes.

    Delegates to state.openai_serving_models which is set to either
    OpenAIServingModels (LLM) or _DiffusionServingModels (pure diffusion).
    """
    handler = getattr(raw_request.app.state, "openai_serving_models", None)
    if handler is not None:
        models = await handler.show_available_models()
        return JSONResponse(content=models.model_dump())
    return JSONResponse(content={"object": "list", "data": []})


router.include_router(images_router)
router.include_router(video_analysis_router)
router.include_router(video_generation_router)
router.include_router(omni_control_router)


if __name__ == "__main__":
    parser = TrackingArgumentParser(description="vLLM-Omni OpenAI-Compatible REST API server")
    parser = make_arg_parser(parser)
    # Ensure that passing --omni won't crash the server.
    # NOTE: the value here does not matter since we are always running the Omni server
    # when __main__ is called, i.e., --omni is only used when called through the entrypoints.
    parser.add_argument("--omni", action="store_true", default=False)
    args = parser.parse_args()
    mark_serve_cli_args(args)
    configure_logging_from_args(args)
    # sync args.model to model_tag, because if we pass the model positionally,
    # args.model will be the default from vLLM's ModelConfig (currently
    # Qwen/Qwen3-0.6B) and crash cryptically.
    if args.model_tag is not None:
        args.model = args.model_tag
    asyncio.run(omni_run_server(args))
