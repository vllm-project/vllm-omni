# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OpenAI-compatible API server bootstrap for vLLM-Omni.

This module owns app construction, server startup, app-state initialization,
and route bodies that have not yet moved to endpoint-owned modules."""

import asyncio
import copy
import dataclasses
import json
import multiprocessing
import multiprocessing.forkserver as forkserver
import os

# Image generation API imports
import random
import signal
import socket
import time
from argparse import Namespace
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from http import HTTPStatus
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
import uvloop
import vllm.envs as envs
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from PIL import Image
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
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionResponse,
)

# yapf conflicts with isort for this block
# yapf: disable
# yapf: enable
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

# vLLM moved `base` from openai.basic.api_router to serve.instrumentator.basic.
# Keep a fallback for older/newer upstream layouts during rebase windows.
from vllm.entrypoints.serve.tokenize.serving import ServingTokenization
from vllm.entrypoints.serve.utils.api_utils import (
    load_aware_call,
    process_lora_modules,
    validate_json_request,
    with_cancellation,
)
from vllm.entrypoints.serve.utils.fingerprint import set_default_fingerprint_mode
from vllm.entrypoints.serve.utils.orca_metrics import metrics_header
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.entrypoints.speech_to_text.transcription.serving import (
    OpenAIServingTranscription,
)
from vllm.entrypoints.speech_to_text.translation.serving import (
    OpenAIServingTranslation,
)
from vllm.exceptions import VLLMClientError, VLLMValidationError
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
from vllm_omni.entrypoints.async_omni import ABORT_TIMEOUT_S, AsyncOmni
from vllm_omni.entrypoints.duplex.openai import (
    OpenAIRealtimeHandler,
    _reject_unavailable_realtime_websocket,
)
from vllm_omni.entrypoints.duplex.serving import OmniDuplexSessionHandler
from vllm_omni.entrypoints.duplex.warmup import (
    _warmup_duplex_realtime,
    lookup_duplex_plugin,
    startup_warmup_kind,
)
from vllm_omni.entrypoints.duplex_omni import DuplexOmni
from vllm_omni.entrypoints.openai import app_state as openai_app_state
from vllm_omni.entrypoints.openai.app_state import (
    ENDPOINT_LOAD_METRICS_FORMAT_HEADER_LABEL,
    OmniAudioGenerate,
    OmniBatchChat,
    Omnichat,
    Omnispeech,
    _get_engine_and_model,
)
from vllm_omni.entrypoints.openai.batch_serving import OmniOpenAIServingChatBatch
from vllm_omni.entrypoints.openai.chat_template import _load_model_chat_template_json
from vllm_omni.entrypoints.openai.diffusion import (
    MAX_UINT32_SEED,
    _generate_with_async_omni,
)
from vllm_omni.entrypoints.openai.errors import (
    InvalidPresetVoiceReferenceError,
    InvalidVoiceReferenceError,
    _create_speech_error_json_response,
    _error_response_to_json_response,
)
from vllm_omni.entrypoints.openai.image_api_utils import (
    SUPPORTED_LAYERED_RESOLUTIONS,
    encode_image_base64_with_compression,
    encode_image_with_compression,
    parse_size,
    validate_layered_layers,
)
from vllm_omni.entrypoints.openai.images.helpers import (
    _build_hunyuan_edit_extra_args,
    _check_max_generated_image_size,
    _choose_output_format,
    _extract_images_from_result,
    _extract_segmentation_instances,
    _generated_size_str,
    _get_max_edit_input_images,
    _load_input_images,
    _load_uploaded_image,
    _parse_json_list_form,
    _supports_segmentation,
    _update_if_not_none,
)
from vllm_omni.entrypoints.openai.live.serving import init_live_app_state, serve_live_session
from vllm_omni.entrypoints.openai.lora import _get_lora_from_json_str, _parse_lora_requests
from vllm_omni.entrypoints.openai.models import serving as openai_models_serving
from vllm_omni.entrypoints.openai.protocol.audio import (
    BatchSpeechRequest,
    OpenAICreateAudioGenerateRequest,
    OpenAICreateSpeechRequest,
)
from vllm_omni.entrypoints.openai.protocol.chat_completion import OmniChatCompletionRequest
from vllm_omni.entrypoints.openai.protocol.images import (
    _INT64_MAX,
    _INT64_MIN,
    ImageData,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageSegmentationResponse,
    ResponseFormat,
    SegmentationMaskFormat,
    stream_image_file_response,
)
from vllm_omni.entrypoints.openai.protocol.rollout import (
    CreateSessionRequest,
    RolloutStepRequest,
)
from vllm_omni.entrypoints.openai.protocol.run import RunRequest
from vllm_omni.entrypoints.openai.protocol.videos import (
    VideoBodiesResponse,
    VideoDeleteResponse,
    VideoDepthResponse,
    VideoGenerationRequest,
    VideoGenerationStatus,
    VideoListResponse,
    VideoResponse,
    VideoSegmentationResponse,
)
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
    LatentEditInput,
    OmniOpenAIServingVideo,
    ReferenceAudio,
    ReferenceImage,
    ReferenceVideo,
)
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler
from vllm_omni.entrypoints.openai.serving_video_stream import create_streaming_video_handler
from vllm_omni.entrypoints.openai.stage_params import (
    get_default_sampling_params_list,
    resolve_diffusion_sampling_params,
)
from vllm_omni.entrypoints.openai.storage import (
    STORAGE_MANAGER,
    BackendLease,
    FileStorageHandle,
    StreamStorageHandle,
    UrlStorageHandle,
)
from vllm_omni.entrypoints.openai.stores import VIDEO_STORE, VIDEO_TASKS
from vllm_omni.entrypoints.openai.utils import get_stage_type
from vllm_omni.entrypoints.openai.video.bodies.helpers import (
    VIDEO_BODIES_MAX_BYTES,
    extract_video_bodies,
    parse_video_bodies_prompts,
    read_json_form_field,
    render_video_bodies_response,
    supports_video_bodies,
)
from vllm_omni.entrypoints.openai.video.depth.helpers import (
    VIDEO_DEPTH_COLORMAPS,
    VIDEO_DEPTH_MAX_BYTES,
    extract_video_depth,
    render_video_depth_response,
    supports_video_depth,
)
from vllm_omni.entrypoints.openai.video.generation.helpers import (
    VIDEO_DELETE_TIMEOUT_S,
    VIDEO_SYNC_TIMEOUT_S,
    VideoRequestResources,
    _cleanup_video,
    _delete_latent_source,
    _latent_source_sweep,
    _lidar_storage_key,
    _parse_video_form,
    _persist_uploaded_reference,
    _run_video_generation_job,
    _status_code_for_video_failure,
    _video_expiry,
    validate_latent_continuation_source,
    video_response_from_request,
    watch_remote_cancel,
)
from vllm_omni.entrypoints.openai.video.proxy_ingress import live_proxy_spec
from vllm_omni.entrypoints.openai.video.segmentation.helpers import (
    VIDEO_SEGMENTATION_MAX_BYTES,
    extract_video_segmentation,
    render_video_segmentation_response,
    supports_video_segmentation,
)
from vllm_omni.entrypoints.openpi.serving import ServingRealtimeRobotOpenPI
from vllm_omni.entrypoints.positronic import router as positronic_router
from vllm_omni.entrypoints.serve import weight_transfer_api
from vllm_omni.entrypoints.serve.omni_control.protocol import OmniSleepRequest, OmniWakeupRequest
from vllm_omni.entrypoints.serve.profile.protocol import ProfileRequest
from vllm_omni.entrypoints.serve.profile.utils import (
    _should_enable_profiler_endpoints,
    raise_for_profile_rpc_failures,
    resolve_profile_stage_ids,
)
from vllm_omni.entrypoints.serve.utils.errors import (
    _create_engine_error_json_response,
    _register_omni_exception_handlers,
)
from vllm_omni.entrypoints.serve.utils.routes import (
    _remove_route_from_router,
    remove_route_from_app,
)
from vllm_omni.entrypoints.utils import PureDiffusionLauncherAdapter, mark_serve_cli_args
from vllm_omni.errors import OmniClientError, WeightUpdateUnavailableError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt, absorb_attention_schedule_extra_args
from vllm_omni.utils.forced_aligner import build_forced_aligner_config
from vllm_omni.utils.tracking_parser import TrackingArgumentParser, TrackingNamespace

logger = init_logger(__name__)
router = APIRouter()
router.include_router(positronic_router)

VIDEO_ABORT_TIMEOUT_S = ABORT_TIMEOUT_S
_ORPHAN_RECONCILE_INTERVAL_SECONDS = 15.0
_JOB_RECORD_PRUNE_INTERVAL_SECONDS = 300.0

profiler_router = APIRouter()


# Server entry points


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
        # TTL sweeping is destructive, so it only runs on the maintenance
        # leader. Start the task paused; ownership callbacks toggle it.
        if hasattr(STORAGE_MANAGER, "set_sweeper_active"):
            STORAGE_MANAGER.set_sweeper_active(False)

        if hasattr(STORAGE_MANAGER, "record_get"):
            # Register this API worker and heartbeat while it serves. Multiple
            # API workers (e.g. --api-server-count > 1) can then share job
            # records and each job's owner is known to the maintenance leader.
            await VIDEO_STORE.start()
            server_lifecycle.push_async_callback(VIDEO_STORE.stop)

            maintenance_task: asyncio.Task[None] | None = None
            maintenance_generation = 0
            storage_lease: BackendLease | None = None

            async def _reconcile_orphans_once(*, active_only: bool = False) -> None:
                # Jobs with a live owner worker (or a local task) are skipped.
                reconcile = getattr(VIDEO_STORE, "reconcile_orphans", None)
                if reconcile is None:
                    return
                skip = await VIDEO_TASKS.keys()
                if active_only:
                    await reconcile(skip=skip, active_only=True)
                else:
                    await reconcile(skip=skip)

            async def _maintenance_loop(generation: int) -> None:
                next_prune = asyncio.get_running_loop().time() + _JOB_RECORD_PRUNE_INTERVAL_SECONDS
                while True:
                    await asyncio.sleep(_ORPHAN_RECONCILE_INTERVAL_SECONDS)
                    lease = storage_lease
                    if lease is None or not lease.held or generation != maintenance_generation:
                        return
                    try:
                        await _reconcile_orphans_once(active_only=True)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("Periodic video orphan reconciliation failed")
                    now = asyncio.get_running_loop().time()
                    if now >= next_prune:
                        prune = getattr(VIDEO_STORE, "prune_expired_jobs", None)
                        if prune is not None:
                            try:
                                expiry = _video_expiry(getattr(app.state, "openai_serving_video", None))
                                await prune(on_expire=expiry)
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                logger.exception("Periodic video job record pruning failed")
                        next_prune = now + _JOB_RECORD_PRUNE_INTERVAL_SECONDS

            async def _become_maintenance_owner() -> None:
                nonlocal maintenance_task, maintenance_generation
                lease = storage_lease
                if lease is None or not lease.held:
                    return
                maintenance_generation += 1
                generation = maintenance_generation
                await _reconcile_orphans_once(active_only=False)
                lease = storage_lease
                if lease is None or not lease.held or generation != maintenance_generation:
                    return
                if hasattr(STORAGE_MANAGER, "set_sweeper_active"):
                    STORAGE_MANAGER.set_sweeper_active(True)
                if maintenance_task is None or maintenance_task.done():
                    maintenance_task = asyncio.create_task(_maintenance_loop(generation))

            async def _lose_maintenance_ownership() -> None:
                nonlocal maintenance_task, maintenance_generation
                maintenance_generation += 1
                if hasattr(STORAGE_MANAGER, "set_sweeper_active"):
                    STORAGE_MANAGER.set_sweeper_active(False)
                if maintenance_task is not None:
                    task = maintenance_task
                    maintenance_task = None
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

            storage_lease = BackendLease(
                STORAGE_MANAGER,
                on_acquired=_become_maintenance_owner,
                on_lost=_lose_maintenance_ownership,
            )
            acquired = await storage_lease.acquire()
            app.state.storage_lease = storage_lease
            # Start the renewal heartbeat before running recovery so a slow
            # reconciliation cannot let the lease expire while it runs.
            await storage_lease.start()
            if acquired:
                await _become_maintenance_owner()
            else:
                logger.warning(
                    "Storage prefix is owned by another live API process; "
                    "skipping maintenance (TTL sweep/recovery) until the lease is available."
                )
            server_lifecycle.push_async_callback(storage_lease.release)
            server_lifecycle.push_async_callback(_lose_maintenance_ownership)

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
        warmup_task: asyncio.Task | None = None
        if warmup_kind is not None:
            # Scheduled before serve_http (which may not return until shutdown).
            # One frontend retries a self-connect; multiple frontends warm
            # their owned replica groups through the local engine.
            warmup_task = asyncio.create_task(_warmup_duplex_realtime(app, args, duplex_warmup_frames))

        if getattr(app.state, "openai_serving_realtime_robot", None) is not None:
            from vllm_omni.protocol.numpy_msgpack import MAX_PAYLOAD_BYTES

            uvicorn_kwargs.setdefault("ws_max_size", MAX_PAYLOAD_BYTES)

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
    state.openai_realtime_handler = OpenAIRealtimeHandler.from_engine_client(engine_client)
    state.engine_client = engine_client
    state.log_stats = not args.disable_log_stats
    state.args = args
    state.sleeping_stages = set()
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
    from vllm_omni.entrypoints.openai.hy_simulmt_realtime import is_hy_simulmt_model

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


def _validate_chat_completion_raw_body(raw_body: dict[str, Any]) -> None:
    """Reject values that upstream ChatCompletionRequest coerces too broadly."""
    if "modalities" in raw_body and raw_body["modalities"] is not None:
        modalities = raw_body["modalities"]
        if not isinstance(modalities, list) or not all(isinstance(m, str) for m in modalities):
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail='modalities must be a list of strings, e.g. ["text", "audio", "image"]',
            )
    if "logprobs" in raw_body and raw_body["logprobs"] is not None and not isinstance(raw_body["logprobs"], bool):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="logprobs must be a boolean (true or false)",
        )


@router.post(
    "/v1/chat/completions",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"content": {"text/event-stream": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_chat_completion(request: OmniChatCompletionRequest, raw_request: Request):
    raw_body = await raw_request.json()
    _validate_chat_completion_raw_body(raw_body)
    metrics_header_format = raw_request.headers.get(ENDPOINT_LOAD_METRICS_FORMAT_HEADER_LABEL, "")
    handler = Omnichat(raw_request)
    if handler is None:
        base_server = getattr(raw_request.app.state, "serving_tokenization", None)
        if base_server is None:
            raise HTTPException(
                status_code=HTTPStatus.NOT_FOUND.value,
                detail="The model does not support Chat Completions API",
            )
        return base_server.create_error_response(message="The model does not support Chat Completions API")
    if request.model == "auto":
        request.model = None
    try:
        generator = await handler.create_chat_completion(request, raw_request)
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except VLLMValidationError as exc:
        return _error_response_to_json_response(create_error_response(exc))
    except Exception as e:
        logger.exception("Chat completion failed: %s", e)
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=str(e)) from e

    if isinstance(generator, ErrorResponse):
        return JSONResponse(
            content=generator.model_dump(),
            status_code=generator.error.code if generator.error else 400,
        )

    elif isinstance(generator, ChatCompletionResponse):
        # Completely bypass Pydantic serialization warnings for multimodal content
        # by converting to dict first, then serializing with warnings suppressed
        import json as json_lib
        import warnings as warnings_module

        # Temporarily suppress ALL Pydantic UserWarnings during serialization
        with warnings_module.catch_warnings():
            warnings_module.filterwarnings("ignore", category=UserWarning)
            warnings_module.filterwarnings("ignore", message=".*Pydantic.*", category=UserWarning)
            try:
                # Use serialize_as_any=True to bypass type checking
                response_dict = generator.model_dump(mode="json", serialize_as_any=True, warnings="none")
                return JSONResponse(
                    content=response_dict,
                    headers=metrics_header(metrics_header_format),
                )
            except Exception:
                # Fallback: convert to JSON string and parse back to avoid any serialization issues
                try:
                    response_json = generator.model_dump_json(warnings="none", serialize_as_any=True)
                    response_dict = json_lib.loads(response_json)
                    return JSONResponse(
                        content=response_dict,
                        headers=metrics_header(metrics_header_format),
                    )
                except Exception:
                    # Last resort: regular dump with warnings suppressed
                    with warnings_module.catch_warnings():
                        warnings_module.filterwarnings("ignore", category=UserWarning)
                        return JSONResponse(
                            content=generator.model_dump(mode="json", warnings="none"),
                            headers=metrics_header(metrics_header_format),
                        )

    return StreamingResponse(content=generator, media_type="text/event-stream")


@router.post(
    "/v1/chat/completions/batch",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
        HTTPStatus.NOT_IMPLEMENTED.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_batch_chat_completion(request: BatchChatCompletionRequest, raw_request: Request):
    raw_body = await raw_request.json()
    _validate_chat_completion_raw_body(raw_body)
    handler = OmniBatchChat(raw_request)
    if handler is None:
        base_server = getattr(raw_request.app.state, "serving_tokenization", None)
        if base_server is None:
            raise HTTPException(
                status_code=HTTPStatus.NOT_FOUND.value,
                detail="The model does not support Chat Completions API",
            )
        return base_server.create_error_response(message="The model does not support Chat Completions API")
    try:
        result = await handler.create_batch_chat_completion(request, raw_request)
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except VLLMValidationError as exc:
        return _error_response_to_json_response(create_error_response(exc))
    except Exception as e:
        logger.exception("Batched chat completion failed: %s", e)
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=str(e)) from e

    if isinstance(result, ErrorResponse):
        return JSONResponse(
            content=result.model_dump(),
            status_code=result.error.code if result.error else 400,
        )
    return JSONResponse(content=result.model_dump(mode="json"))


_remove_route_from_router(router, "/v1/audio/speech", {"POST"})


def _unsupported_api_response(raw_request: Request, api_name: str) -> JSONResponse:
    """404 for a route whose serving handler is not configured on this server."""
    message = f"The model does not support {api_name}"
    base_server = getattr(raw_request.app.state, "serving_tokenization", None)
    if base_server is None:
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND.value, detail=message)
    err = base_server.create_error_response(
        message=message,
        err_type="NotFoundError",
        status_code=HTTPStatus.NOT_FOUND,
    )
    return _error_response_to_json_response(err, status_code=HTTPStatus.NOT_FOUND)


@router.post(
    "/v1/audio/speech",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"content": {"audio/*": {}, "text/event-stream": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_speech(request: OpenAICreateSpeechRequest, raw_request: Request):
    """Generate speech audio from text using the loaded TTS model.

    Args:
        request: Speech synthesis request in OpenAI-compatible format.
        raw_request: Raw FastAPI request for accessing app state.

    Returns:
        The generated audio response, or an OpenAI-style error payload when
        the request cannot be fulfilled.

    Raises:
        HTTPException: If the server does not support speech generation or the
        synthesis request fails unexpectedly.
    """
    handler = Omnispeech(raw_request)
    if handler is None:
        return _unsupported_api_response(raw_request, "Speech API")
    if request.model == "auto":
        request.model = None

    try:
        result = await handler.create_speech(request, raw_request)
        if isinstance(result, ErrorResponse):
            return _error_response_to_json_response(result)
        return result
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except Exception as e:
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=str(e)) from e


@router.post(
    "/v1/audio/speech/batch",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"model": dict},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_speech_batch(request: BatchSpeechRequest, raw_request: Request):
    handler = Omnispeech(raw_request)
    if handler is None:
        return _unsupported_api_response(raw_request, "Speech API")
    if request.model == "auto":
        request.model = None

    try:
        result = await handler.create_speech_batch(request)
        if isinstance(result, ErrorResponse):
            return _error_response_to_json_response(result)
        # exclude_none so optional per-item fields are omitted rather than
        # serialized as null: errored items drop `usage`/`audio_data`/`media_type`,
        # successful items drop `error`. Matches the documented batch response shape.
        return JSONResponse(content=result.model_dump(exclude_none=True))
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except (ValueError, VLLMClientError) as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=str(e)) from e


@router.post(
    "/v1/audio/generate",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"content": {"audio/*": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
@load_aware_call
async def create_audio_generate(request: OpenAICreateAudioGenerateRequest, raw_request: Request):
    handler = OmniAudioGenerate(raw_request)
    if handler is None:
        return _unsupported_api_response(raw_request, "Audio Generate API")
    try:
        result = await handler.create_audio_generate(request, raw_request)
        if isinstance(result, ErrorResponse):
            return _error_response_to_json_response(result)
        return result
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except Exception as e:
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=str(e)) from e


@router.get(
    "/v1/audio/voices",
    responses={
        HTTPStatus.OK.value: {"model": dict},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def list_voices(raw_request: Request):
    """List available TTS voices exposed by the loaded speech model.

    Args:
        raw_request: Raw FastAPI request for accessing app state.

    Returns:
        A JSON payload containing the sorted set of supported speaker names, or
        an OpenAI-style error response when the current server configuration
        does not support the Speech API.
    """
    handler = Omnispeech(raw_request)
    if handler is None:
        return _create_speech_error_json_response(
            "The model does not support Speech API",
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
        )

    speakers = sorted(handler._get_available_voices())

    # Get uploaded speakers details
    uploaded_speakers = []
    if hasattr(handler, "uploaded_speakers"):
        for voice_name, info in handler.uploaded_speakers.items():
            voice_entry = {
                "id": voice_name,
                "name": info.get("name", voice_name),
                "consent": info.get("consent", ""),
                "created_at": info.get("created_at", 0),
                "file_size": info.get("file_size", 0),
                "mime_type": info.get("mime_type", ""),
                "embedding_source": info.get("embedding_source", "audio"),
                "embedding_dim": info.get("embedding_dim"),
            }
            if info.get("ref_text"):
                voice_entry["ref_text"] = info["ref_text"]
            if info.get("speaker_description"):
                voice_entry["speaker_description"] = info["speaker_description"]
            uploaded_speakers.append(voice_entry)

    return JSONResponse(content={"voices": speakers, "uploaded_voices": uploaded_speakers})


def _resolve_api_server_count(args: Namespace, client_config: OmniClientConfig | None) -> int:
    """Resolve frontend topology once, from the launcher's client configuration."""
    requested = getattr(args, "api_server_count", None)
    actual = 1 if client_config is None else client_config.get("client_count")
    if type(actual) is not int or actual < 1:
        raise ValueError("API client configuration requires a positive integer client_count")
    if requested is not None and (type(requested) is not int or requested < 1 or requested != actual):
        raise ValueError("API server count does not match the frontend launch configuration")
    return actual


def _reject_process_local_state_with_multiple_api_workers(raw_request: Request, operation: str) -> None:
    """Reject access to frontend state that is not shared across API workers."""
    api_server_count = getattr(raw_request.app.state, "api_server_count", None)
    if type(api_server_count) is not int or api_server_count < 1:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
            detail="API worker topology is not initialized.",
        )
    if api_server_count > 1:
        raise HTTPException(
            status_code=HTTPStatus.CONFLICT.value,
            detail=(
                f"{operation} is not supported with --api-server-count > 1 because "
                "the operation uses process-local frontend state"
            ),
        )


@router.post(
    "/v1/audio/voices",
    responses={
        HTTPStatus.OK.value: {"model": dict},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def upload_voice(
    raw_request: Request,
    audio_sample: UploadFile | None = File(None),
    speaker_embedding: str | None = Form(None),
    consent: str = Form(...),
    name: str = Form(...),
    ref_text: str | None = Form(None),
    speaker_description: str | None = Form(None),
):
    """Upload a new voice for voice cloning.

    Accepts either an audio file or a pre-computed speaker embedding vector.
    These are mutually exclusive: provide one or the other.

    When using ``audio_sample``, the server stores the audio and extracts the
    speaker embedding on first use (Base task models only).

    When using ``speaker_embedding``, pass a JSON-encoded list of floats
    (1024-dim for 0.6B, 2048-dim for 1.7B). The voice is stored as a
    safetensors file and is immediately ready for use.

    Args:
        audio_sample: Audio file (max 10MB). Mutually exclusive with speaker_embedding.
        speaker_embedding: JSON-encoded float list. Mutually exclusive with audio_sample.
        consent: Consent recording ID
        name: Name for the new voice
        ref_text: Optional transcript of the audio for ICL (in-context
            learning) mode. When provided, voice clone requests using this
            voice will produce higher quality results.
        speaker_description: Optional free-form description of the voice
            (e.g. "warm speaker", "energetic narrator").
        raw_request: Raw FastAPI request

    Returns:
        JSON response with voice information
    """
    handler = Omnispeech(raw_request)
    if handler is None:
        return _create_speech_error_json_response(
            "The model does not support Speech API",
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
        )

    try:
        if speaker_embedding is not None and audio_sample is not None:
            return _create_speech_error_json_response("'audio_sample' and 'speaker_embedding' are mutually exclusive")
        if speaker_embedding is not None:
            result = await handler.upload_voice_embedding(speaker_embedding, consent, name)
        elif audio_sample is not None:
            result = await handler.upload_voice(
                audio_sample,
                consent,
                name,
                ref_text=ref_text,
                speaker_description=speaker_description,
            )
        else:
            return _create_speech_error_json_response("Either 'audio_sample' or 'speaker_embedding' must be provided")

        result["id"] = name.strip().lower()
        return JSONResponse(content={"success": True, "voice": result})

    except ValueError as e:
        return _create_speech_error_json_response(str(e))
    except Exception as e:
        logger.exception(f"Failed to upload voice: {e}")
        return _create_speech_error_json_response(
            f"Failed to upload voice: {str(e)}",
            err_type="InternalServerError",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.delete(
    "/v1/audio/voices/{name}",
    responses={
        HTTPStatus.OK.value: {"model": dict},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def delete_voice(name: str, raw_request: Request):
    """Delete an uploaded voice.

    Deletes the voice sample and associated metadata. Also removes any
    cached voice clone prompts for this voice.

    Args:
        name: Name of the voice to delete
        raw_request: Raw FastAPI request

    Returns:
        JSON response indicating success or failure
    """
    handler = Omnispeech(raw_request)
    if handler is None:
        return _create_speech_error_json_response(
            "The model does not support Speech API",
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
        )

    try:
        # Delete the voice
        await handler.delete_voice(name)
        return JSONResponse(content={"success": True, "message": f"Voice '{name}' deleted successfully"})
    except InvalidPresetVoiceReferenceError as e:
        return _create_speech_error_json_response(
            str(e),
            err_type="ForbiddenError",
            status_code=HTTPStatus.FORBIDDEN,
        )
    except InvalidVoiceReferenceError as e:
        return _create_speech_error_json_response(
            str(e),
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
        )
    except ValueError as e:
        return _create_speech_error_json_response(str(e))
    except Exception as e:
        logger.exception(f"Failed to delete voice '{name}': {e}")
        return _create_speech_error_json_response(
            f"Failed to delete voice: {str(e)}",
            err_type="InternalServerError",
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.websocket("/v1/audio/speech/stream")
async def streaming_speech(websocket: WebSocket):
    """WebSocket endpoint for streaming text input TTS.

    Accepts text incrementally and returns audio for the buffered text on
    input.done, which flushes without closing the connection. See
    serving_speech_stream.py for protocol.
    """
    handler = getattr(websocket.app.state, "openai_streaming_speech", None)
    if handler is None:
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "error",
                "message": "Streaming speech is not available",
            }
        )
        await websocket.close()
        return
    await handler.handle_session(websocket)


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


@router.websocket("/v1/realtime")
async def realtime_websocket(websocket: WebSocket):
    """WebSocket endpoint for OpenAI-style realtime interactions."""
    duplex_handler = getattr(websocket.app.state, "openai_serving_duplex", None)
    duplex_query = websocket.query_params.get("duplex")
    use_duplex_realtime = duplex_handler is not None and (
        duplex_query is None or (isinstance(duplex_query, str) and duplex_query.lower() in {"1", "true", "on"})
    )
    if use_duplex_realtime and duplex_handler is not None:
        if await _reject_multi_api_duplex(websocket):
            return
        await duplex_handler.handle_realtime_session(websocket)
        return

    if isinstance(duplex_query, str) and duplex_query.lower() in {"1", "true", "on"}:
        await websocket.accept()
        await websocket.send_json({"type": "error", "code": "unsupported", "error": "VAD realtime is not enabled"})
        await websocket.close(code=1008)
        return

    from vllm_omni.entrypoints.openai.hy_simulmt_realtime import handle_hy_simulmt_realtime

    if await handle_hy_simulmt_realtime(websocket, getattr(websocket.app.state, "openai_serving_transcription", None)):
        return

    chat = getattr(websocket.app.state, "openai_serving_chat", None)
    if chat is not None and getattr(chat, "_ming3_speech_service", None) is not None:
        from vllm_omni.entrypoints.openai.ming3_realtime import Ming3RealtimeConnection

        await Ming3RealtimeConnection(websocket, chat).handle_connection()
        return

    realtime_handler = getattr(websocket.app.state, "openai_realtime_handler", None)
    if realtime_handler is None:
        await _reject_unavailable_realtime_websocket(websocket)
        return

    await realtime_handler.handle_websocket(websocket)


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


async def _reject_multi_api_duplex(websocket: WebSocket) -> bool:
    count = getattr(websocket.app.state, "api_server_count", None)
    if count is None or (type(count) is int and count == 1):
        return False
    error = "Duplex sessions require initialized API worker topology."
    if type(count) is int and count > 1:
        engine_client = getattr(websocket.app.state, "engine_client", None)
        config = getattr(engine_client, "duplex_session_config", None)
        capabilities = getattr(engine_client, "duplex_capabilities", None)
        if getattr(config, "replica_policy", None) != "least_sessions":
            error = "Duplex sessions with multiple API workers require replica_policy=least_sessions."
        elif getattr(capabilities, "supports_session_resume", None) is not False:
            # Session credentials and replay state are local to each frontend;
            # the shared socket cannot route reconnects back to their owner.
            error = "Duplex session resume routing across API workers is not supported."
        else:
            return False
    await websocket.accept()
    await websocket.send_json(
        {
            "type": "error",
            "error": error,
            "code": "multi_api_duplex_unsupported",
        }
    )
    await websocket.close(code=1008)
    return True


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


# Image generation API endpoints


def _build_image_response_metrics(
    *,
    response_metrics: Any,
    stage_durations: Any,
    peak_memory_mb: Any,
) -> dict[str, Any]:
    """Merge detailed stage metrics with the legacy image timing fields."""
    metrics = dict(response_metrics) if isinstance(response_metrics, dict) else {}
    metrics["stage_durations"] = stage_durations or None
    metrics["peak_memory_mb"] = float(peak_memory_mb) if peak_memory_mb else None
    return metrics


def _image_json_response(response: Any) -> Any:
    """Serialize an image response with orjson.

    Image responses carry multi-megabyte base64 strings, which the default
    FastAPI JSON path (``json.dumps``) serializes several times slower. The
    JSON document is the same; streaming responses pass through unchanged.
    """
    if not isinstance(response, ImageGenerationResponse):
        return response
    try:
        import orjson
    except ImportError:
        return response
    return Response(content=orjson.dumps(response.model_dump(mode="json")), media_type="application/json")


def _build_image_generation_response(
    *,
    images: list[Image.Image],
    request: ImageGenerationRequest,
    stage_durations: Any,
    peak_memory_mb: Any,
    response_metrics: Any = None,
) -> ImageGenerationResponse | StreamingResponse:
    """Encode generated images and apply the requested response format."""
    output_format = _choose_output_format(request.output_format or "png", None)
    if request.response_format == ResponseFormat.FILE:
        return stream_image_file_response(
            [
                encode_image_with_compression(
                    image, format=output_format, output_compression=request.output_compression
                )
                for image in images
            ],
            output_format,
        )

    image_data = [
        ImageData(
            b64_json=encode_image_base64_with_compression(
                image, format=output_format, output_compression=request.output_compression
            ),
            revised_prompt=None,
        )
        for image in images
    ]
    response_kwargs: dict[str, Any] = {
        "created": int(time.time()),
        "data": image_data,
        "output_format": output_format,
        "metrics": _build_image_response_metrics(
            response_metrics=response_metrics,
            stage_durations=stage_durations,
            peak_memory_mb=peak_memory_mb,
        ),
    }
    size = _generated_size_str(images, request.size)
    if size is not None:
        response_kwargs["size"] = size
    return ImageGenerationResponse(**response_kwargs)


@router.post(
    "/v1/images/generations",
    dependencies=[Depends(validate_json_request)],
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": ImageGenerationResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def generate_images(
    request: ImageGenerationRequest, raw_request: Request
) -> ImageGenerationResponse | StreamingResponse:
    """Generate images from text prompts using diffusion models.

    OpenAI DALL-E compatible endpoint for text-to-image generation.
    Only supports multi-stage omni mode with diffusion stages.

    Args:
        request: Image generation request with prompt and parameters
        raw_request: Raw FastAPI request for accessing app state

    Returns:
        ImageGenerationResponse with generated images as base64 PNG

    Raises:
        HTTPException: For validation errors, missing engine, or generation failures
    """
    if "x2i" not in raw_request.app.state.supported_tasks:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value, detail="The model does not support image generation"
        )

    request_timestamp = float(getattr(raw_request.state, "request_timestamp", time.time()))
    # Get engine client (AsyncOmni) from app state
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request)

    if request.model == "auto":
        request.model = None

    if request.model is not None and request.model != model_name:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=(f"Model mismatch: request specifies '{request.model}' but server is running '{model_name}'."),
        )

    try:
        width: int | None = None
        height: int | None = None
        # Unify request construction for any multi-stage pipeline to avoid
        # divergence between /v1/images and /v1/chat/completions.
        if len(stage_configs) > 1:
            chat_handler = getattr(raw_request.app.state, "openai_serving_chat", None)
            if chat_handler is None:
                logger.warning("openai_serving_chat is not initialized for multi-stage /v1/images/generations")
                raise HTTPException(
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                    detail="openai_serving_chat is not initialized for multi-stage image generation.",
                )

            extra_body: dict[str, Any] = {
                **({"seed": request.seed} if request.seed is not None else {}),
                **({"num_outputs_per_prompt": request.n} if "n" in request.model_fields_set else {}),
            }
            if request.size is not None:
                width, height = parse_size(request.size)
                app_state_args = getattr(raw_request.app.state, "args", None)
                _check_max_generated_image_size(app_state_args, width, height)
                extra_body["size"] = request.size
            if request.negative_prompt is not None:
                extra_body["negative_prompt"] = request.negative_prompt
            if request.num_inference_steps is not None:
                extra_body["num_inference_steps"] = request.num_inference_steps
            if request.guidance_scale is not None:
                extra_body["guidance_scale"] = request.guidance_scale
            if request.true_cfg_scale is not None:
                extra_body["true_cfg_scale"] = request.true_cfg_scale
            if request.flow_shift is not None:
                extra_body["flow_shift"] = request.flow_shift
            if request.layers is not None:
                # Layered models (e.g. Qwen-Image-Layered) read the requested
                # layer count from ``extra_body``; the single-stage and
                # multi-stage edit paths already forward it here.
                extra_body["layers"] = request.layers
            if request.extra_params is not None:
                extra_body["extra_params"] = request.extra_params
            if request.generator_device is not None:
                extra_body["generator_device"] = request.generator_device
            if request.lora is not None:
                # Keep /images validation semantics: invalid LoRA should fail with 400.
                _parse_lora_requests(request.lora)
                extra_body["lora"] = request.lora
            if request.bot_task is not None:
                extra_body["bot_task"] = request.bot_task
            if request.use_system_prompt is not None:
                extra_body["use_system_prompt"] = request.use_system_prompt
            if request.system_prompt is not None:
                extra_body["system_prompt"] = request.system_prompt
            if request.return_stage_metrics is not None:
                extra_body["return_stage_metrics"] = request.return_stage_metrics
            for extra_key, extra_value in (request.model_extra or {}).items():
                extra_body.setdefault(extra_key, extra_value)

            generation_result = await chat_handler.generate_diffusion_images(
                prompt=request.prompt,
                extra_body=extra_body,
                request_id=f"img_gen-{random_uuid()}",
                raw_request=raw_request,
                arrival_time=request_timestamp,
            )
            if isinstance(generation_result, ErrorResponse):
                return JSONResponse(
                    status_code=generation_result.error.code if generation_result.error else 400,
                    content=generation_result.model_dump(),
                )
            flat_images, stage_durations, peak_memory_mb, _, response_metrics = generation_result
            return _build_image_generation_response(
                images=flat_images,
                request=request,
                stage_durations=stage_durations,
                peak_memory_mb=peak_memory_mb,
                response_metrics=response_metrics,
            )

        # Build params - pass through user values directly
        prompt = OmniTextPrompt(prompt=request.prompt, modalities=["image"])
        if request.negative_prompt is not None:
            prompt["negative_prompt"] = request.negative_prompt
        gen_params = resolve_diffusion_sampling_params(get_default_sampling_params_list(engine_client))
        if "n" in request.model_fields_set:
            gen_params.num_outputs_per_prompt = request.n
        extra_args = {**gen_params.extra_args, **(request.extra_params or {})}
        if request.use_system_prompt is not None:
            extra_args["use_system_prompt"] = request.use_system_prompt
        if request.system_prompt is not None:
            extra_args["system_prompt"] = request.system_prompt
        if request.bot_task is not None:
            extra_args["bot_task"] = request.bot_task
        if request.flow_shift is not None:
            extra_args["flow_shift"] = request.flow_shift
        if extra_args:
            gen_params.extra_args = extra_args
        try:
            # The params were built before extra_args was set, and the inline stage client's clone()
            # does not re-run __post_init__, so move the schedule onto the typed field here.
            absorb_attention_schedule_extra_args(gen_params, override=True)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
        # Parse per-request LoRA (compatible with chat's extra_body.lora shape).
        lora_requests, lora_scales = _parse_lora_requests(request.lora)
        _update_if_not_none(gen_params, "lora_request", lora_requests)
        _update_if_not_none(gen_params, "lora_scale", lora_scales)

        # Parse and add size if provided
        if request.size:
            width, height = parse_size(request.size)
            size_str = f"{width}x{height}"
        else:
            size_str = "model default"

        # Keep AR stage target grid in sync with requested output size.
        # GLM-Image consumes target_h/target_w via mm_processor_kwargs.
        if width is not None and height is not None:
            prompt["mm_processor_kwargs"] = {
                "target_h": height,
                "target_w": width,
            }
            # Backward-compatible fallback for processors reading top-level fields.
            prompt["height"] = height
            prompt["width"] = width
        app_state_args = getattr(raw_request.app.state, "args", None)
        _check_max_generated_image_size(app_state_args, width, height)

        _update_if_not_none(gen_params, "width", width)
        _update_if_not_none(gen_params, "height", height)

        # 3.3 Add optional parameters ONLY if provided
        _update_if_not_none(gen_params, "num_inference_steps", request.num_inference_steps)
        _update_if_not_none(gen_params, "guidance_scale", request.guidance_scale)
        _update_if_not_none(gen_params, "true_cfg_scale", request.true_cfg_scale)
        # Whitelisted per-request sampling grid (e.g. QwenImage21Pipeline's sigmas).
        _update_if_not_none(gen_params, "sigmas", (request.model_extra or {}).get("sigmas"))
        # Image modality on video pipelines (e.g. LingBot T2I) may need num_frames=1.
        _update_if_not_none(gen_params, "num_frames", (request.model_extra or {}).get("num_frames"))
        if request.seed is not None:
            gen_params.seed = request.seed
        elif gen_params.seed is None:
            gen_params.seed = random.randint(0, MAX_UINT32_SEED)
        _update_if_not_none(gen_params, "generator_device", request.generator_device)
        _update_if_not_none(gen_params, "layers", request.layers)

        request_id = f"img_gen-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)

        logger.debug(f"Generating {request.n} image(s) {size_str}")

        # Generate images using AsyncOmni.
        result = await _generate_with_async_omni(
            engine_client=engine_client,
            gen_params=gen_params,
            stage_configs=stage_configs,
            prompt=prompt,
            request_id=request_id,
            arrival_time=request_timestamp,
        )

        if result is None:
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                detail="No output generated from multi-stage pipeline.",
            )

        # Extract images from result
        images = _extract_images_from_result(result)

        logger.debug(f"Successfully generated {len(images)} image(s)")

        stage_durations = getattr(result, "stage_durations", None)
        peak_memory_mb = getattr(result, "peak_memory_mb", None)
        response_metrics = getattr(result, "metrics", None) if request.return_stage_metrics else None
        return _image_json_response(
            _build_image_generation_response(
                images=images,
                request=request,
                stage_durations=stage_durations,
                peak_memory_mb=peak_memory_mb,
                response_metrics=response_metrics,
            )
        )

    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as e:
        logger.info("Client error during image generation: %s", e)
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e))
    except Exception as e:
        logger.exception(f"Image generation failed: {e}")
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Image generation failed: {str(e)}"
        )


@router.post(
    "/v1/images/edits",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": ImageGenerationResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def edit_images(
    raw_request: Request,
    image: list[UploadFile] | None = File(None),
    image_array: list[UploadFile] | None = File(None, alias="image[]"),
    url: list[str] | None = Form(None),
    url_array: list[str] | None = Form(None, alias="url[]"),
    prompt: str = Form(...),
    model: str | None = Form(None),
    n: int | None = Form(None, ge=1, le=10),
    size: str = Form("auto"),
    response_format: str = Form("b64_json"),
    output_format: str | None = Form("png"),
    background: str | None = Form("auto"),
    output_compression: Annotated[int, Form(ge=0, le=100)] = 100,
    stream: bool = Form(False),
    user: str | None = Form(None),  # unused now
    # vllm-omni extensions for image editing
    mask_image: str | UploadFile | None = None,
    reference_image: str | UploadFile | None = None,
    # vllm-omni extensions for diffusion control
    negative_prompt: str | None = Form(None),
    num_inference_steps: int | None = Form(None, ge=1, le=200),
    guidance_scale: float | None = Form(None, ge=0.0, le=20.0),
    guidance_scale_2: float | None = Form(None, ge=0.0, le=20.0),
    strength: float | None = Form(None),
    true_cfg_scale: float | None = Form(None, ge=0.0, le=20.0),
    seed: int | None = Form(None, ge=_INT64_MIN, le=_INT64_MAX),
    generator_device: str | None = Form(None),
    # vllm-omni extension for per-request LoRA.
    lora: str | None = Form(None),  # Json string
    # vllm-omni extension for layered models (e.g., Qwen-Image-Layered)
    layers: int | None = Form(None),
    resolution: int | None = Form(None),  # See SUPPORTED_LAYERED_RESOLUTIONS
    # /v1/images/edits is always IT2I; only the prompting knobs are exposed.
    bot_task: str | None = Form(None),
    sys_type: str | None = Form(None),
    system_prompt: str | None = Form(None),
    return_stage_metrics: bool | None = Form(None),
) -> ImageGenerationResponse:
    """
    OpenAI-compatible image edit endpoint.
    """

    if "x2i" not in raw_request.app.state.supported_tasks:
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE.value, detail="The model does not support image generation"
        )

    # 1. get engine and model
    request_timestamp = float(getattr(raw_request.state, "request_timestamp", time.time()))
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request)
    if model == "auto":
        model = None
    if model is not None and model != model_name:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=(f"Model mismatch: request specifies '{model}' but server is running '{model_name}'."),
        )
    # 2. get output format & compression
    output_format = _choose_output_format(output_format, background)
    if response_format != "b64_json":
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Only response_format 'b64_json' is supported now.",
        )
    if stream and len(stage_configs) <= 1:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="stream=true is only supported for multi-stage image editing pipelines.",
        )
    try:
        # 2. Build prompt & images params
        cot_output = None
        omni_prompt = OmniTextPrompt(prompt=prompt, modalities=["image"])
        if negative_prompt is not None:
            omni_prompt["negative_prompt"] = negative_prompt
        input_images_list = []
        images = image or image_array
        urls = url or url_array
        if images:
            input_images_list.extend(images)
        if urls:
            input_images_list.extend(urls)
        if not input_images_list:
            raise HTTPException(status_code=422, detail="Field 'image' or 'url' is required")
        # Reject oversized multi-image edit requests before fetching or decoding
        # any inputs. This keeps over-limit URL requests from burning network,
        # CPU, and memory on work that will be rejected anyway.
        max_input_images = _get_max_edit_input_images(raw_request, engine_client)
        if max_input_images is not None and len(input_images_list) > max_input_images:
            detail = (
                "Received multiple input images. Only a single image is supported by this model."
                if max_input_images == 1
                else (
                    f"Received {len(input_images_list)} input images. "
                    f"At most {max_input_images} images are supported by this model."
                )
            )
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=detail,
            )
        # Match the offline path: RGB normalize when the caller opts into
        # Hunyuan-aware behavior. RGBA/P uploads otherwise diverge from offline.
        normalize_edit_images_rgb = bot_task is not None or sys_type is not None
        pil_images = await _load_input_images(input_images_list, normalize_rgb=normalize_edit_images_rgb)
        omni_prompt["multi_modal_data"] = {}
        omni_prompt["multi_modal_data"]["image"] = pil_images

        if mask_image is not None:
            # Mask role is different (alpha channel matters); never normalize.
            loaded = await _load_input_images([mask_image], normalize_rgb=False)
            omni_prompt["multi_modal_data"]["mask_image"] = loaded[0]

        if reference_image is not None:
            loaded = await _load_input_images([reference_image], normalize_rgb=normalize_edit_images_rgb)
            omni_prompt["multi_modal_data"]["reference_image"] = loaded[0]

        if not any(get_stage_type(cfg) == "diffusion" for cfg in stage_configs):
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                detail="No diffusion stage found in multi-stage pipeline.",
            )
        gen_params = resolve_diffusion_sampling_params(get_default_sampling_params_list(engine_client))
        app_state_args = getattr(raw_request.app.state, "args", None)
        _update_if_not_none(gen_params, "num_outputs_per_prompt", n)
        # 3.1 Parse per-request LoRA (compatible with chat's extra_body.lora shape).
        lora_dict = _get_lora_from_json_str(lora)
        lora_requests, lora_scales = _parse_lora_requests(lora_dict)
        _update_if_not_none(gen_params, "lora_request", lora_requests)
        _update_if_not_none(gen_params, "lora_scale", lora_scales)
        # 3.2 Validate resolution if provided
        if resolution is not None and resolution not in SUPPORTED_LAYERED_RESOLUTIONS:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=f"Invalid resolution {resolution}. Supported resolutions: {SUPPORTED_LAYERED_RESOLUTIONS}.",
            )
        # 3.2.1 Validate layers if provided
        try:
            layers = validate_layered_layers(layers)
        except ValueError as e:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=str(e),
            ) from e
        # 3.2.2 Check for conflicting size and resolution parameters
        if resolution is not None and size.lower() != "auto":
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail="Cannot specify both 'resolution' and 'size'. "
                "Use 'resolution' with size='auto', or use 'size' without 'resolution'.",
            )

        # 3.3 Parse and add size if provided
        width, height = None, None
        size_was_auto = size.lower() == "auto"
        if size_was_auto:
            if resolution is None:
                # No resolution specified, use input image size
                width, height = pil_images[0].size
            # else: let pipeline calculate dimensions based on resolution
        else:
            width, height = parse_size(size)

        _check_max_generated_image_size(app_state_args, width, height, resolution)

        size_str = f"{width}x{height}" if width is not None and height is not None else "auto"

        # Keep AR stage target grid in sync with requested output size.
        # GLM-Image consumes target_h/target_w via mm_processor_kwargs.
        if width is not None and height is not None:
            omni_prompt["mm_processor_kwargs"] = {
                "target_h": height,
                "target_w": width,
            }
            # Backward-compatible fallback for processors reading top-level fields.
            omni_prompt["height"] = height
            omni_prompt["width"] = width

        _update_if_not_none(gen_params, "width", width)
        _update_if_not_none(gen_params, "height", height)
        gen_params.width_not_provided = size_was_auto
        gen_params.height_not_provided = size_was_auto

        # 3.4 Add optional parameters ONLY if provided
        _update_if_not_none(gen_params, "num_inference_steps", num_inference_steps)
        _update_if_not_none(gen_params, "guidance_scale", guidance_scale)
        _update_if_not_none(gen_params, "guidance_scale_2", guidance_scale_2)
        _update_if_not_none(gen_params, "strength", strength)
        _update_if_not_none(gen_params, "true_cfg_scale", true_cfg_scale)
        # If seed is not provided, generate a random one to ensure
        # a proper generator is initialized in the backend.
        # This fixes issues where using the default global generator
        # might produce blurry images in some environments.
        if seed is not None:
            gen_params.seed = seed
        elif gen_params.seed is None:
            gen_params.seed = random.randint(0, MAX_UINT32_SEED)
        _update_if_not_none(gen_params, "generator_device", generator_device)
        _update_if_not_none(gen_params, "layers", layers)
        _update_if_not_none(gen_params, "resolution", resolution)

        extra_args = dict(getattr(gen_params, "extra_args", {}) or {})
        edit_extra_args = _build_hunyuan_edit_extra_args(
            bot_task=bot_task,
            sys_type=sys_type,
            system_prompt=system_prompt,
        )
        extra_args.update(edit_extra_args)
        if extra_args:
            gen_params.extra_args = extra_args

        # 4. Generate images
        request_id = f"img_edit-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        logger.debug(f"Generating {n} image(s) {size_str}")

        if len(stage_configs) > 1:
            # Multi-stage pipeline (e.g. GLM-Image AR+Diffusion): route through
            # the chat handler so the AR stage gets correct max_tokens and
            # target_h/w (same path as /v1/images/generations).
            chat_handler = getattr(raw_request.app.state, "openai_serving_chat", None)
            if chat_handler is None:
                raise HTTPException(
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                    detail="openai_serving_chat is not initialized for multi-stage image editing.",
                )

            extra_body: dict[str, Any] = {
                **({"seed": seed} if seed is not None else {}),
                **({"num_outputs_per_prompt": n} if n is not None else {}),
            }
            # size="auto" resolves width/height from input image; forwarding
            # those would override AR-driven `<img_ratio_*>` token selection.
            if not size_was_auto:
                if width is not None:
                    extra_body["width"] = width
                if height is not None:
                    extra_body["height"] = height
            if negative_prompt is not None:
                extra_body["negative_prompt"] = negative_prompt
            if num_inference_steps is not None:
                extra_body["num_inference_steps"] = num_inference_steps
            if guidance_scale is not None:
                extra_body["guidance_scale"] = guidance_scale
            if guidance_scale_2 is not None:
                extra_body["guidance_scale_2"] = guidance_scale_2
            if strength is not None:
                extra_body["strength"] = strength
            if true_cfg_scale is not None:
                extra_body["true_cfg_scale"] = true_cfg_scale
            if layers is not None:
                extra_body["layers"] = layers
            if resolution is not None:
                extra_body["resolution"] = resolution
            if lora is not None:
                # Validate LoRA, then pass through.
                lora_dict = _get_lora_from_json_str(lora)
                _parse_lora_requests(lora_dict)
                extra_body["lora"] = lora_dict
            if bot_task is not None:
                extra_body["bot_task"] = bot_task
            if sys_type is not None:
                extra_body["sys_type"] = sys_type
            if system_prompt is not None:
                extra_body["system_prompt"] = system_prompt
            if return_stage_metrics is not None:
                extra_body["return_stage_metrics"] = return_stage_metrics

            prompt_text = omni_prompt.get("prompt", "")
            generation_result = await chat_handler.generate_diffusion_images(
                prompt=prompt_text,
                extra_body=extra_body,
                reference_images=pil_images,
                request_id=request_id,
                arrival_time=request_timestamp,
                stream=stream,
                model=model_name,
                output_format=output_format,
                output_compression=output_compression,
                size=size_str,
                raw_request=raw_request,
            )
            if stream and not isinstance(generation_result, ErrorResponse):
                return StreamingResponse(
                    content=generation_result,
                    media_type="text/event-stream",
                )
            if isinstance(generation_result, ErrorResponse):
                raise HTTPException(
                    status_code=generation_result.error.code if generation_result.error else 400,
                    detail=generation_result.message,
                )
            images, stage_durations, peak_memory_mb, cot_output, response_metrics = generation_result
        else:
            # Single-stage diffusion: use the direct path.
            result = await _generate_with_async_omni(
                engine_client=engine_client,
                gen_params=gen_params,
                stage_configs=stage_configs,
                prompt=omni_prompt,
                request_id=request_id,
            )
            images = _extract_images_from_result(result)
            stage_durations = getattr(result, "stage_durations", None)
            peak_memory_mb = getattr(result, "peak_memory_mb", None)
            response_metrics = getattr(result, "metrics", None) if return_stage_metrics else None

        if images is None:
            images = []
        logger.debug(f"Successfully generated {len(images)} image(s)")

        # Encode images to base64
        image_data = [
            ImageData(
                b64_json=encode_image_base64_with_compression(
                    img, format=output_format, output_compression=output_compression
                ),
                revised_prompt=None,
            )
            for img in images
        ]

        return _image_json_response(
            ImageGenerationResponse(
                created=int(time.time()),
                data=image_data,
                output_format=output_format,
                size=_generated_size_str(images, size_str),
                cot_output=cot_output,
                metrics=_build_image_response_metrics(
                    response_metrics=response_metrics,
                    stage_durations=stage_durations,
                    peak_memory_mb=peak_memory_mb,
                ),
            )
        )

    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as e:
        logger.info("Client error during image edit: %s", e)
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e))
    except Exception as e:
        logger.exception(f"Image edit failed: {e}")
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Image edit failed: {str(e)}")


@router.post(
    "/v1/images/segmentations",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": ImageSegmentationResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def segment_image(
    raw_request: Request,
    image: UploadFile | None = File(None),
    prompt: str = Form(""),
    boxes: str | None = Form(None),  # JSON [[x0, y0, x1, y1], ...] in pixels
    box_labels: str | None = Form(None),  # JSON [1 | 0, ...]: positive or negative exemplar
    score_threshold: Annotated[float | None, Form(ge=0, le=1)] = None,
    mask_threshold: Annotated[float | None, Form(ge=0, le=1)] = None,
    mask_format: SegmentationMaskFormat = Form(SegmentationMaskFormat.PNG),
    model: str | None = Form(None),
) -> ImageSegmentationResponse:
    """Segment every instance of a text and/or exemplar-box concept in one image."""
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request)
    if model not in (None, "auto", model_name):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model mismatch: request specifies '{model}' but server is running '{model_name}'.",
        )
    if not _supports_segmentation(raw_request, engine_client):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model '{model_name}' does not support image segmentation.",
        )
    if image is None:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Upload the input 'image'.")
    box_list = _parse_json_list_form(boxes, "boxes")
    label_list = _parse_json_list_form(box_labels, "box_labels")
    if not prompt.strip() and not box_list:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value, detail="Provide a text 'prompt', exemplar 'boxes', or both."
        )
    try:
        request_id = f"img_seg-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        pil_image = await _load_uploaded_image(image)
        omni_prompt = OmniTextPrompt(prompt=prompt.strip(), multi_modal_data={"image": pil_image})
        extra_args: dict[str, Any] = {}
        for key, value in (
            ("boxes", box_list),
            ("box_labels", label_list),
            ("score_threshold", score_threshold),
            ("mask_threshold", mask_threshold),
        ):
            if value is not None:
                extra_args[key] = value
        result = await _generate_with_async_omni(
            engine_client=engine_client,
            gen_params=OmniDiffusionSamplingParams(extra_args=extra_args),
            stage_configs=stage_configs,
            prompt=omni_prompt,
            request_id=request_id,
        )
        width, height = pil_image.size
        return ImageSegmentationResponse(
            created=int(time.time()),
            model=model_name,
            width=width,
            height=height,
            mask_format=mask_format,
            data=_extract_segmentation_instances(result, mask_format),
        )
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except ValueError as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e))
    except Exception as e:
        logger.exception("Image segmentation failed: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Image segmentation failed: {e}"
        ) from e


@router.post(
    "/v1/videos/segmentations",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": VideoSegmentationResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def segment_video(
    raw_request: Request,
    video: UploadFile | None = File(None),
    prompt: str = Form(""),
    prompts: str | None = Form(None),  # JSON ["other concept", ...], tracked alongside ``prompt``
    mask_video: bool = Form(False),
    model: str | None = Form(None),
) -> Response:
    """Track every instance of one or more text concepts through a video."""
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request)
    if model not in (None, "auto", model_name):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model mismatch: request specifies '{model}' but server is running '{model_name}'.",
        )
    if not supports_video_segmentation(raw_request, engine_client):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model '{model_name}' does not support video segmentation.",
        )
    if video is None:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Upload the input 'video'.")
    extra_prompts = _parse_json_list_form(prompts, "prompts")
    if not prompt.strip() and not extra_prompts:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Provide a text 'prompt'.")
    path = None
    try:
        request_id = f"vid_seg-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        suffix = os.path.splitext(video.filename or "")[1].lower() or ".mp4"
        path = await _persist_uploaded_reference(
            video, field_name="video", suffix=suffix, max_bytes=VIDEO_SEGMENTATION_MAX_BYTES
        )
        omni_prompt = OmniTextPrompt(prompt=prompt.strip(), multi_modal_data={"video": path})
        extra_args: dict[str, Any] = {"prompts": extra_prompts} if extra_prompts else {}
        result = await _generate_with_async_omni(
            engine_client=engine_client,
            gen_params=OmniDiffusionSamplingParams(extra_args=extra_args),
            stage_configs=stage_configs,
            prompt=omni_prompt,
            request_id=request_id,
        )
        payload = extract_video_segmentation(result)
        # Build and serialize off the event loop: a long video's response can be tens of MB.
        body = await asyncio.to_thread(render_video_segmentation_response, payload, model_name, mask_video)
        return Response(content=body, media_type="application/json")
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except ValueError as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e))
    except Exception as e:
        logger.exception("Video segmentation failed: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Video segmentation failed: {e}"
        ) from e
    finally:
        if path is not None and os.path.exists(path):
            os.unlink(path)


@router.post(
    "/v1/videos/depth",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": VideoDepthResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def estimate_video_depth(
    raw_request: Request,
    video: UploadFile | None = File(None),
    input_size: int | None = Form(None),
    max_res: int | None = Form(None),
    frame_stride: int | None = Form(None),
    colormap: str = Form("grayscale"),
    return_depth: bool = Form(False),
    model: str | None = Form(None),
) -> Response:
    """Estimate depth and, with multi-view models, cameras for the frames of a video.

    The served pipeline validates ``input_size``, ``max_res`` and
    ``frame_stride``, including whether it takes a frame stride at all, and is
    told through ``return_confidence`` whether raw maps were requested.

    Args:
        raw_request: The HTTP request.
        video: The uploaded video.
        input_size: Network input size; the model's default when omitted.
        max_res: Bound on the longer side of the returned maps.
        frame_stride: Estimate every ``frame_stride``-th frame, for models
            that sample frames.
        colormap: Rendering of the depth video.
        return_depth: Also return the raw maps as a base64 NPZ archive.
        model: Must match the served model when given.

    Returns:
        A JSON ``VideoDepthResponse``, or an error response of the engine.

    Raises:
        HTTPException: 400 for a model mismatch, a model without video depth
            support, a missing upload, an unknown colormap or a request the
            pipeline rejects; 500 for other failures.
    """
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request)
    if model not in (None, "auto", model_name):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model mismatch: request specifies '{model}' but server is running '{model_name}'.",
        )
    if not supports_video_depth(raw_request, engine_client):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model '{model_name}' does not support video depth estimation.",
        )
    if video is None:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Upload the input 'video'.")
    if colormap not in VIDEO_DEPTH_COLORMAPS:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"colormap must be one of {', '.join(VIDEO_DEPTH_COLORMAPS)}, got {colormap!r}.",
        )
    path = None
    try:
        request_id = f"vid_depth-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        suffix = os.path.splitext(video.filename or "")[1].lower() or ".mp4"
        path = await _persist_uploaded_reference(
            video, field_name="video", suffix=suffix, max_bytes=VIDEO_DEPTH_MAX_BYTES
        )
        options = (("input_size", input_size), ("max_res", max_res), ("frame_stride", frame_stride))
        extra_args = {key: value for key, value in options if value is not None}
        extra_args["return_confidence"] = return_depth
        result = await _generate_with_async_omni(
            engine_client=engine_client,
            gen_params=OmniDiffusionSamplingParams(extra_args=extra_args),
            stage_configs=stage_configs,
            prompt=OmniTextPrompt(prompt="", multi_modal_data={"video": path}),
            request_id=request_id,
        )
        payload = extract_video_depth(result)
        # Encode off the event loop: a long video's depth video and raw maps can be hundreds of MB.
        body = await asyncio.to_thread(render_video_depth_response, payload, model_name, colormap, return_depth)
        return Response(content=body, media_type="application/json")
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except ValueError as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e))
    except Exception as e:
        logger.exception("Video depth estimation failed: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Video depth estimation failed: {e}"
        ) from e
    finally:
        if path is not None and os.path.exists(path):
            os.unlink(path)


@router.post(
    "/v1/videos/bodies",
    response_model=None,
    responses={
        HTTPStatus.OK.value: {"model": VideoBodiesResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
@with_cancellation
async def estimate_video_bodies(
    raw_request: Request,
    video: UploadFile | None = File(None),
    frames: UploadFile | str | None = File(None),
    intrinsics: UploadFile | str | None = File(None),
    use_masks: bool = Form(True),
    return_vertices: bool = Form(False),
    model: str | None = Form(None),
) -> Response:
    """Reconstruct a 3D human body for every person box of a video.

    Args:
        raw_request: The incoming request.
        video: The uploaded video or still image.
        frames: JSON, inline or as a file part: the people to reconstruct as
            ``[{"frame_index": i, "instances": [{"id": .., "box": [..], "mask": ..}]}]``,
            the ``frames`` of a ``/v1/videos/segmentations`` response.
        intrinsics: JSON, inline or as a file part: one 3x3 camera matrix, one
            per video frame, or an object keyed by frame index.
        use_masks: Whether to give the instances' masks to the network.
        return_vertices: Whether to return the meshes as a base64 NPZ.
        model: Served model name; must match when given.

    Returns:
        A JSON ``VideoBodiesResponse``, or the engine's error response.

    Raises:
        HTTPException: 400 for a model mismatch, a model without support, a
            missing video, or invalid ``frames`` or ``intrinsics``; 500 when
            estimation fails.
    """
    engine_client, model_name, stage_configs = _get_engine_and_model(raw_request)
    if model not in (None, "auto", model_name):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model mismatch: request specifies '{model}' but server is running '{model_name}'.",
        )
    if not supports_video_bodies(raw_request, engine_client):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"Model '{model_name}' does not support 3D body estimation.",
        )
    if video is None:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail="Upload the input 'video'.")
    path = None
    try:
        request_id = f"vid_bodies-{random_uuid()}"
        raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
        extra_args = await asyncio.to_thread(
            parse_video_bodies_prompts,
            await read_json_form_field(frames, "frames"),
            await read_json_form_field(intrinsics, "intrinsics"),
            return_vertices,
        )
        extra_args.update(use_masks=use_masks, return_vertices=return_vertices)
        suffix = os.path.splitext(video.filename or "")[1].lower() or ".mp4"
        path = await _persist_uploaded_reference(
            video, field_name="video", suffix=suffix, max_bytes=VIDEO_BODIES_MAX_BYTES
        )
        result = await _generate_with_async_omni(
            engine_client=engine_client,
            gen_params=OmniDiffusionSamplingParams(extra_args=extra_args),
            stage_configs=stage_configs,
            prompt=OmniTextPrompt(prompt="", multi_modal_data={"video": path}),
            request_id=request_id,
        )
        payload = extract_video_bodies(result)
        body = await asyncio.to_thread(render_video_bodies_response, payload, model_name)
        return Response(content=body, media_type="application/json")
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except ValueError as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e))
    except Exception as e:
        logger.exception("3D body estimation failed: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"3D body estimation failed: {e}"
        ) from e
    finally:
        if path is not None and os.path.exists(path):
            os.unlink(path)


@router.post(
    "/v1/videos",
    responses={
        HTTPStatus.OK.value: {"model": VideoResponse},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def create_video(
    raw_request: Request,
    ctx: tuple[
        VideoGenerationRequest,
        OmniOpenAIServingVideo,
        str,
        ReferenceImage | None,
        ReferenceVideo | None,
        ReferenceAudio | None,
        VideoRequestResources,
        LatentEditInput | None,
    ] = Depends(_parse_video_form),
) -> VideoResponse:
    """Create an asynchronous video generation job.

    Accepts multipart form-data (see ``_parse_video_form`` for parameters),
    persists a queued job record, and starts generation in the background.

    """
    (
        request,
        handler,
        effective_model_name,
        reference_image,
        reference_video,
        reference_audio,
        resources,
        latent_edit_input,
    ) = ctx

    task: asyncio.Task[None] | None = None
    ref = None
    try:
        continue_from = await validate_latent_continuation_source(handler, request)
        ref = video_response_from_request(effective_model_name, request, handler.resolve_video_params(request))
        ref.remixed_from_video_id = continue_from
        try:
            await VIDEO_STORE.register_job_owner(ref.id)
        except Exception as exc:
            logger.exception("Failed to persist video job ownership for %s", ref.id)
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                detail="Failed to persist video job metadata; please retry.",
            ) from exc
        await VIDEO_STORE.upsert(ref.id, ref)
        task = asyncio.create_task(
            _run_video_generation_job(
                handler,
                request,
                ref.id,
                reference_image,
                reference_video,
                reference_audio,
                resources=resources,
                app_state=raw_request.app.state,
                latent_edit_input=latent_edit_input,
            )
        )
        # A task cancelled before its first step never enters its finally block.
        task.add_done_callback(lambda _: resources.cleanup())
        watcher = asyncio.create_task(watch_remote_cancel(ref.id, task, handler))
        task.add_done_callback(lambda _: watcher.cancel())
        await VIDEO_TASKS.upsert(ref.id, task)
    except BaseException:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        resources.cleanup()
        if ref is not None:
            with suppress(Exception):
                await VIDEO_STORE.pop(ref.id)
            with suppress(Exception):
                await VIDEO_STORE.clear_job_controls(ref.id)
        raise
    return ref


@router.post(
    "/v1/videos/sync",
    responses={
        HTTPStatus.OK.value: {"content": {"video/mp4": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def create_video_sync(
    raw_request: Request,
    ctx: tuple[
        VideoGenerationRequest,
        OmniOpenAIServingVideo,
        str,
        ReferenceImage | None,
        ReferenceVideo | None,
        ReferenceAudio | None,
        VideoRequestResources,
        LatentEditInput | None,
    ] = Depends(_parse_video_form),
) -> Response:
    """Synchronous video generation endpoint.

    Accepts the same form parameters as ``POST /v1/videos`` but blocks until
    generation completes and returns raw video bytes (``video/mp4``) directly.
    Designed for benchmark and testing scenarios.

    Metadata is returned via response headers ``X-Request-Id``,
    ``X-Model``, and ``X-Inference-Time-S``.
    """
    (
        request,
        handler,
        effective_model_name,
        reference_image,
        reference_video,
        reference_audio,
        resources,
        latent_edit_input,
    ) = ctx
    request_id = f"video_sync-{random_uuid()}"
    raw_request.state.request_metadata = RequestResponseMetadata(request_id=request_id)
    started_at = time.perf_counter()
    try:
        handler.reject_async_only_outputs(request)
        await validate_latent_continuation_source(handler, request)
        result = await asyncio.wait_for(
            handler.generate_video_bytes(
                request,
                request_id,
                reference_image=reference_image,
                reference_video=reference_video,
                reference_audio=reference_audio,
                latent_edit_input=latent_edit_input,
                cache_latents=False,
            ),
            timeout=VIDEO_SYNC_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=HTTPStatus.GATEWAY_TIMEOUT.value,
            detail=f"Video generation timed out after {VIDEO_SYNC_TIMEOUT_S}s.",
        )
    except (EngineGenerateError, EngineDeadError) as exc:
        return _create_engine_error_json_response(raw_request, exc)
    except HTTPException:
        raise
    except OmniClientError as exc:
        logger.info("Client error during sync video generation: %s", exc)
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        logger.exception("Sync video generation failed for request_id=%s", request_id)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
            detail=f"Video generation failed: {str(exc)}",
        ) from exc
    finally:
        resources.cleanup()
    inference_time_s = time.perf_counter() - started_at

    return Response(
        content=result.video_bytes,
        media_type="video/mp4",
        headers={
            "X-Request-Id": request_id,
            "X-Model": effective_model_name,
            "X-Inference-Time-S": f"{inference_time_s:.3f}",
            "X-Stage-Durations": json.dumps(result.stage_durations, separators=(",", ":")),
            "X-Peak-Memory-MB": f"{result.peak_memory_mb:.3f}",
        },
    )


@router.get("/v1/videos", response_model=VideoListResponse)
async def list_videos(
    after: str | None = None,
    limit: int | None = Query(None, ge=0, le=100),
    order: Annotated[Literal["asc", "desc"], Query()] = "desc",
):
    """List stored video generation jobs.

    Args:
        after: Optional cursor indicating the last seen video ID.
        limit: Optional maximum number of jobs to return.
        order: Sort order for the returned jobs by creation time.

    Returns:
        A ``VideoListResponse`` containing paginated job metadata and cursor
        information.
    """
    jobs = await VIDEO_STORE.list_values()
    jobs.sort(key=lambda j: j.created_at, reverse=order == "desc")

    if after is not None:
        idx = next((i for i, job in enumerate(jobs) if job.id == after), None)
        jobs = [] if idx is None else jobs[idx + 1 :]

    has_more = False
    if limit is not None:
        has_more = len(jobs) > limit
        jobs = jobs[:limit]

    first_id, last_id = None, None
    if len(jobs) > 0:
        first_id = jobs[0].id
        last_id = jobs[-1].id

    return VideoListResponse(data=jobs, has_more=has_more, first_id=first_id, last_id=last_id)


@router.get("/v1/videos/{video_id}", response_model=None)
async def retrieve_video(video_id: str) -> VideoResponse | JSONResponse:
    """Retrieve metadata for a previously created video job.

    Args:
        video_id: Identifier returned by ``POST /v1/videos``.

    Returns:
        The stored ``VideoResponse`` for the requested job.

    Raises:
        HTTPException: If the video job does not exist.
    """
    job = await VIDEO_STORE.get(video_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video not found")
    if job.status == VideoGenerationStatus.FAILED:
        status_code = _status_code_for_video_failure(job.error)
        content = job.model_dump(mode="json")
        if content.get("error") is not None:
            content["error"]["code"] = status_code
        return JSONResponse(
            content=content,
            status_code=status_code,
        )
    return job


@router.delete("/v1/videos/{video_id}")
async def delete_video(video_id: str, raw_request: Request) -> VideoDeleteResponse:
    """Delete a stored video job and any generated output.

    In-flight jobs get a bounded engine abort, then frontend cancel. The job
    is re-read afterwards so a completed save is not orphaned. With multiple
    API workers, cancellation is requested through the job's shared cancel
    record and the owning worker cancels its local task.

    Args:
        video_id: Identifier of the video job to delete.

    Returns:
        A ``VideoDeleteResponse`` confirming the job was removed.

    Raises:
        HTTPException: If the video job does not exist, cancellation is still
        in progress, or output is not yet ready for a completed job.
    """
    handler = getattr(raw_request.app.state, "openai_serving_video", None)
    job = await VIDEO_STORE.get(video_id)
    if job is None:
        if await _delete_latent_source(handler, video_id, marked_only=True):
            return VideoDeleteResponse(id=video_id, deleted=True)
        raise HTTPException(status_code=404, detail="Video not found")

    if job.status in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS):
        if handler is not None:
            try:
                await asyncio.wait_for(handler.abort_request(video_id), timeout=VIDEO_ABORT_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.warning(
                    "Timed out aborting video request %s after %.1fs; "
                    "engine abort is best-effort until the current batch drains",
                    video_id,
                    VIDEO_ABORT_TIMEOUT_S,
                )
            except Exception:
                logger.exception("Failed to abort in-flight video request %s", video_id)

        task = await VIDEO_TASKS.get(video_id)
        if task is not None:
            task.cancel()
            try:
                # Allow the abort budget while shielding artifact cleanup from a second cancellation.
                await asyncio.wait_for(asyncio.shield(task), timeout=VIDEO_ABORT_TIMEOUT_S + VIDEO_DELETE_TIMEOUT_S)
            except asyncio.TimeoutError:
                raise HTTPException(status_code=409, detail="Cancellation in progress. Please try again later.")
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise

            job = await VIDEO_STORE.get(video_id)
            if job is None:
                await _delete_latent_source(handler, video_id)
                return VideoDeleteResponse(id=video_id, deleted=True)
            if job.status in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS):
                await _cleanup_video(video_id)
                await _delete_latent_source(handler, video_id)
                await VIDEO_STORE.pop(video_id)
                return VideoDeleteResponse(id=job.id, deleted=True)
        else:
            owner, owner_known = await VIDEO_STORE.job_owner(video_id)
            if not owner_known:
                raise HTTPException(
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                    detail="Unable to determine the worker owning this video job; please retry.",
                )
            owner_alive = owner is not None and await VIDEO_STORE.is_worker_alive(owner)
            local_owner = owner == getattr(VIDEO_STORE, "worker_id", None)
            if not owner_alive or local_owner:
                # The owning worker is gone, or this worker no longer has a
                # local task for an in-progress job (e.g. a prior cancellation
                # cleanup failed partway and the user is retrying DELETE).
                await _cleanup_video(video_id)
                await _delete_latent_source(handler, video_id)
                await VIDEO_STORE.pop(video_id)
                return VideoDeleteResponse(id=job.id, deleted=True)
            # The task runs in another live API worker: request cancellation
            # through the shared control record and wait for that worker to
            # finish its normal cancellation cleanup.
            if not await VIDEO_STORE.request_cancel(video_id):
                raise HTTPException(
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                    detail="Failed to request video job cancellation; please retry.",
                )
            deadline = asyncio.get_running_loop().time() + VIDEO_ABORT_TIMEOUT_S + VIDEO_DELETE_TIMEOUT_S
            while asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.2)
                latest = await VIDEO_STORE.get(video_id)
                if latest is None:
                    await _delete_latent_source(handler, video_id)
                    return VideoDeleteResponse(id=video_id, deleted=True)
                if latest.status not in (VideoGenerationStatus.QUEUED, VideoGenerationStatus.IN_PROGRESS):
                    await _cleanup_video(video_id)
                    await _delete_latent_source(handler, video_id)
                    await VIDEO_STORE.pop(video_id)
                    return VideoDeleteResponse(id=job.id, deleted=True)
            raise HTTPException(status_code=409, detail="Cancellation in progress. Please try again later.")

    if job.status is VideoGenerationStatus.FAILED:
        # Partial artifacts may exist before their descriptors are published.
        await _cleanup_video(video_id)
        await _delete_latent_source(handler, video_id)
        await VIDEO_STORE.pop(video_id)
        return VideoDeleteResponse(id=job.id, deleted=True)

    if job.file_name is None:
        raise HTTPException(status_code=409, detail="Video output not yet available. Please try again later.")

    await _delete_latent_source(handler, video_id)
    # Always try to remove both payloads; delete() is idempotent when absent.
    await STORAGE_MANAGER.delete(_lidar_storage_key(video_id))
    await STORAGE_MANAGER.delete(video_id)
    await VIDEO_STORE.pop(video_id)
    return VideoDeleteResponse(id=job.id, deleted=True)


@router.get("/v1/videos/{video_id}/content")
async def download_video(video_id: str, variant: Literal["video", "lidar"] = "video") -> Response:
    """Download a generated file for a completed video job.

    Args:
        video_id: Identifier of the video job whose output should be returned.
        variant: Which downloadable asset to return. ``video`` (default) is the
            MP4; ``lidar`` is the numeric LiDAR file of a joint generation job.

    Returns:
        A ``FileResponse`` for local storage, a ``RedirectResponse`` to a
        presigned object-store URL, or a ``StreamingResponse`` that proxies the
        artifact from the storage backend.

    Raises:
        HTTPException: If the job does not exist, failed, is still in progress,
        has no asset of that variant, or the file is missing from storage.
    """
    job = await VIDEO_STORE.get(video_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video not found")

    if job.status == VideoGenerationStatus.FAILED:
        raise HTTPException(status_code=422, detail="Video generation failed. Check job status for error details.")
    if job.status != VideoGenerationStatus.COMPLETED:
        raise HTTPException(status_code=404, detail="Generation is still in-progress")

    media_type: str
    if variant == "lidar":
        if job.lidar is None:
            raise HTTPException(status_code=404, detail="This job has no LiDAR output")
        storage_key, media_type, file_name = _lidar_storage_key(video_id), job.lidar.media_type, job.lidar.file_name
    else:
        storage_key, media_type = video_id, job.media_type
        file_name = job.file_name or f"{video_id}.{job.file_extension}"

    file_handle = await STORAGE_MANAGER.open(storage_key)
    if file_handle is None:
        raise HTTPException(status_code=404, detail=f"Generated {variant} file not found in storage")
    if isinstance(file_handle, FileStorageHandle):
        return FileResponse(path=file_handle.path, media_type=media_type, filename=file_name)
    if isinstance(file_handle, UrlStorageHandle):
        # Presigned URL: let the client fetch the object from the object store.
        return RedirectResponse(url=file_handle.url, status_code=HTTPStatus.FOUND.value)
    if isinstance(file_handle, StreamStorageHandle):
        return StreamingResponse(
            STORAGE_MANAGER.iter_chunks(storage_key),
            media_type=media_type,
            headers={"content-disposition": f'attachment; filename="{file_name}"'},
        )

    raise HTTPException(
        status_code=500, detail=f"Server generated an unsupported file storage handle for file id {video_id}"
    )


@profiler_router.post("/start_profile")
async def start_profile(raw_request: Request, request: ProfileRequest | None = None):
    """Start profiling for the engine.

    Args:
        request: Optional request body with stages to profile.
            - stages: List of stage IDs to profile. Defaults to configured stages.

    Example:
        POST /start_profile
        {"stages": [0, 1]}  # Profile only stages 0 and 1
    """
    try:
        engine_client = raw_request.app.state.engine_client
        stages = resolve_profile_stage_ids(
            getattr(engine_client, "stage_configs", None), request.stages if request else None
        )
        logger.info("Starting profiler for stages: %s", stages if stages is not None else "all")
        # Forward only supplied per-session overrides. AsyncOmni.start_profile
        # already accepts these; a stages-only body stays a stages-only call.
        profile_kwargs: dict[str, Any] = {}
        if request is not None:
            if request.profile_prefix is not None:
                profile_kwargs["profile_prefix"] = request.profile_prefix
            if request.delay_iterations is not None:
                profile_kwargs["delay_iterations"] = request.delay_iterations
            if request.max_iterations is not None:
                profile_kwargs["max_iterations"] = request.max_iterations
            if request.profiler_kwargs is not None:
                profile_kwargs["profiler_kwargs"] = request.profiler_kwargs
        results = await engine_client.start_profile(stages=stages, **profile_kwargs)
        raise_for_profile_rpc_failures(results)
        logger.info("Profiler started.")
        return JSONResponse(content={"status": "SUCCESS"})
    except Exception as e:
        logger.exception("Failed to start profiler: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Failed to start profiler: {str(e)}"
        )


@profiler_router.post("/stop_profile")
async def stop_profile(raw_request: Request, request: ProfileRequest | None = None):
    """Stop profiling for the engine.

    Args:
        request: Optional request body with stages to stop profiling.
            - stages: List of stage IDs to stop profiling. Defaults to configured stages.

    Example:
        POST /stop_profile
        {"stages": [0, 1]}  # Stop profiling only stages 0 and 1
    """
    try:
        engine_client = raw_request.app.state.engine_client
        stages = resolve_profile_stage_ids(
            getattr(engine_client, "stage_configs", None), request.stages if request else None
        )
        logger.info("Stopping profiler for stages: %s", stages if stages is not None else "all")
        results = await engine_client.stop_profile(stages=stages)
        raise_for_profile_rpc_failures(results)
        logger.info("Profiler stopped.")
        return JSONResponse(content={"status": "SUCCESS"})
    except Exception as e:
        logger.exception("Failed to stop profiler: %s", e)
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Failed to stop profiler: {str(e)}"
        )


@router.post("/v1/omni/sleep")
async def omni_sleep(request: OmniSleepRequest, raw_request: Request):
    _reject_process_local_state_with_multiple_api_workers(raw_request, "Sleep")
    engine_client = raw_request.app.state.engine_client
    sleeping_set = raw_request.app.state.sleeping_stages
    if not hasattr(engine_client, "sleep"):
        raise HTTPException(status_code=501, detail="Engine does not support sleep")
    if isinstance(getattr(engine_client, "_idle_timeout_s", None), (int, float)):
        raise HTTPException(status_code=409, detail="Automatic idle sleep owns the lifecycle")
    try:
        acks = await engine_client.sleep(stage_ids=request.stage_ids, level=request.level)
    except ValueError as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Failed to sleep: {e}") from e
    finally:
        # Mirror the engine: a failed sleep may still leave stages for wakeup to reach.
        sleeping_set.update([sid for sid in request.stage_ids if await engine_client.is_sleeping(stage_ids=[sid])])
    return {
        "status": "SUCCESS",
        "acks": [dataclasses.asdict(a) if dataclasses.is_dataclass(a) and not isinstance(a, type) else a for a in acks],
    }


@router.post("/v1/omni/wakeup")
async def omni_wakeup(request: OmniWakeupRequest, raw_request: Request):
    _reject_process_local_state_with_multiple_api_workers(raw_request, "Wakeup")
    engine_client = raw_request.app.state.engine_client
    sleeping_set = raw_request.app.state.sleeping_stages
    if isinstance(getattr(engine_client, "_idle_timeout_s", None), (int, float)):
        raise HTTPException(status_code=409, detail="Automatic idle sleep owns the lifecycle")
    if not any(sid in sleeping_set for sid in request.stage_ids):
        return {"status": "SKIPPED", "reason": "Target stages are not sleeping."}
    if not hasattr(engine_client, "wake_up"):
        raise HTTPException(status_code=501, detail="Engine does not support wake_up")
    try:
        acks = await engine_client.wake_up(stage_ids=request.stage_ids)
    except NotImplementedError:
        raise
    except ValueError as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=f"Failed to wake up: {e}") from e
    for sid in request.stage_ids:
        if sid in sleeping_set:
            sleeping_set.remove(sid)
    return {
        "status": "SUCCESS",
        "acks": [dataclasses.asdict(a) if dataclasses.is_dataclass(a) and not isinstance(a, type) else a for a in acks],
    }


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
