# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Project initialized model declarations and serving policy into discovery.

Construction runs once after app initialization and endpoint restrictions.
Requests only read this projection and the frontend's local execution gate.
No model/config resolver, backend RPC, health probe, or generation is involved.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Literal, cast

from fastapi import FastAPI
from fastapi.routing import APIRoute, APIWebSocketRoute
from starlette.datastructures import State
from vllm.logger import init_logger

from vllm_omni.config.endpoint_policy import EndpointRestriction, route_requires_full_pipeline
from vllm_omni.entrypoints.openai.protocol.capabilities import (
    CapabilityExecution,
    CapabilityInputProfile,
    CapabilityModel,
    CapabilityOperation,
    CapabilityRoute,
    CapabilityRouteReference,
    CapabilityStage,
    Exposure,
    OmniCapabilitiesResponse,
)
from vllm_omni.entrypoints.openai.serving_policy import (
    duplex_admission_error,
    get_image_stage_configs,
    get_ming3_chat_handler,
    get_route_handler,
    get_video_stage_configs,
    handler_exposure,
    image_edit_error,
    image_generation_error,
    requires_image_chat,
    single_api_exposure,
    video_generation_error,
)
from vllm_omni.request_capabilities import (
    ImageGeometry,
    InputConstraint,
    ParameterConstraint,
    RequestConstraints,
    RuntimeServingMetadata,
)
from vllm_omni.serving_capabilities import OPERATIONS, CapabilityProfile, OperationId, ServingCapabilities

ExecutionState = Literal["unpaused", "paused", "unknown"]
RouteKey = tuple[str, str, str]
logger = init_logger(__name__)

_OPERATION_ROUTES: dict[OperationId, tuple[RouteKey, ...]] = {
    "chat": (("http", "POST", "/v1/chat/completions"),),
    "image_generation": (("http", "POST", "/v1/images/generations"),),
    "image_edit": (("http", "POST", "/v1/images/edits"),),
    "video_generation": (
        ("http", "POST", "/v1/videos"),
        ("http", "POST", "/v1/videos/sync"),
        ("websocket", "WEBSOCKET", "/v1/realtime/video"),
    ),
    "speech": (("http", "POST", "/v1/audio/speech"),),
    "audio_generation": (("http", "POST", "/v1/audio/generate"),),
}


def _field(value: object, name: str, default: object = None) -> object:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _stage_projection(stages: Sequence[object]) -> tuple[CapabilityStage, ...]:
    projected = []
    for stage in stages:
        stage_id = _field(stage, "stage_id")
        if stage_id is None:
            continue
        stage_type = _field(stage, "stage_type", "unknown")
        stage_type = getattr(stage_type, "value", stage_type)
        raw_inputs = _field(stage, "input_sources", _field(stage, "engine_input_source", ()))
        inputs = raw_inputs if isinstance(raw_inputs, Sequence) else ()
        projected.append(CapabilityStage(id=str(stage_id), type=str(stage_type), depends_on=[str(s) for s in inputs]))
    return tuple(projected)


def _initialized_image_geometry(engine: object) -> ImageGeometry:
    """Read completed replica snapshots, including remote membership changes."""
    pools = getattr(engine, "stage_pools", ())
    if pools:
        runtime = [
            getattr(client, "serving_metadata", None)
            for pool in pools
            if getattr(getattr(pool, "stage_client", None), "final_output_type", None) == "image"
            for client in tuple(pool.clients)
            if client is not None
        ]
    else:
        runtime = [
            getattr(stage, "serving_metadata", None)
            for stage in getattr(engine, "stage_metadata", ())
            if getattr(stage, "final_output_type", None) == "image"
        ]
    geometries = [item.image_geometry if isinstance(item, RuntimeServingMetadata) else None for item in runtime]
    if geometries and geometries[0] is not None and all(item == geometries[0] for item in geometries):
        return geometries[0]
    return ImageGeometry()


def _with_geometry(profile: CapabilityInputProfile, geometry: ImageGeometry) -> CapabilityInputProfile:
    routes = []
    for route in profile.routes:
        request = route.request
        if request is not None and request.mask is not None and request.mask.support == "supported":
            request = request.model_copy(update={"mask": request.mask.model_copy(update={"geometry": geometry})})
            route = route.model_copy(update={"request": request})
        routes.append(route)
    return profile.model_copy(update={"routes": routes})


def _supports_video_refinement(handler: object) -> bool:
    """Video refinement accepts a source clip independently of latent-mask editing."""
    from vllm_omni.entrypoints.openai.serving_video import OmniOpenAIServingVideo

    if not isinstance(handler, OmniOpenAIServingVideo):
        return False
    _, metadata = handler._resolve_diffusion_metadata()
    return any(item.refinement_output_sizes for item in metadata)


def _realtime_image_limit(diffusion_config: object, stages: Sequence[object]) -> int:
    """Read the ordered image limit from the same model metadata as the streaming handler."""
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
    from vllm_omni.entrypoints.openai.serving_video import _stage_diffusion_model_class_name

    names = [getattr(diffusion_config, "model_class_name", None)]
    names.extend(_stage_diffusion_model_class_name(stage) for stage in stages)
    for name in names:
        if isinstance(name, str):
            metadata = get_diffusion_model_metadata(name)
            if metadata.image_only_references:
                return metadata.max_multimodal_image_inputs or 1
    return 1


def _route_request(
    profile: CapabilityProfile,
    path: str,
    *,
    stage_count: int,
    state: State,
    geometry: ImageGeometry,
    image_limit: int | None,
    native_diffusion: bool,
) -> RequestConstraints | None:
    """Complete request facts for this adapter path, constructed only at startup."""
    video_route = path in {"/v1/videos", "/v1/videos/sync", "/v1/realtime/video"}
    if video_route:
        if profile.support == "unsupported":
            return None
        request = profile.request or RequestConstraints()
    elif profile.request is None or profile.support != "supported":
        return None
    else:
        request = profile.request
    inputs, parameters = dict(request.inputs), dict(request.parameters)
    mask, continuation = request.mask, request.continuation
    if path in {"/v1/images/generations", "/v1/images/edits"}:
        route_parameters = {
            "width": ParameterConstraint(support="supported", type="integer", minimum=1),
            "height": ParameterConstraint(support="supported", type="integer", minimum=1),
            "output_format": ParameterConstraint(support="supported", type="string"),
        }
        for name, constraint in route_parameters.items():
            parameters.setdefault(name, constraint)
        if path.endswith("/edits"):
            image = inputs.get("image")
            if image is not None and image.support == "supported" and image_limit is not None:
                maximum = min(image.max_count, image_limit) if image.max_count is not None else image_limit
                inputs["image"] = image.model_copy(update={"max_count": maximum})
            parameters["response_format"] = ParameterConstraint(support="supported", type="string", enum=("b64_json",))
            if stage_count > 1:
                for role in ("mask_image", "reference_image"):
                    inputs[role] = InputConstraint(support="unsupported", max_count=0)
                if mask is not None:
                    mask = mask.model_copy(update={"support": "unsupported"})
            elif not native_diffusion:
                for role in ("mask_image", "reference_image"):
                    inputs[role] = InputConstraint()
                mask = None
            elif mask is not None and mask.support == "supported":
                mask = mask.model_copy(update={"geometry": geometry})
            parameters["stream"] = ParameterConstraint(
                support="supported", type="boolean", enum=(False, True) if stage_count > 1 else (False,)
            )
        else:
            for role in ("image", "mask_image", "reference_image"):
                inputs[role] = InputConstraint(support="unsupported", max_count=0)
        output_maximum = getattr(getattr(state, "args", None), "max_generated_image_size", None)
        request = request.model_copy(
            update={"max_output_pixels": output_maximum if type(output_maximum) is int and output_maximum > 0 else None}
        )
    elif video_route:
        route_parameters = {
            "width": ParameterConstraint(support="supported", type="integer", minimum=1),
            "height": ParameterConstraint(support="supported", type="integer", minimum=1),
            "num_frames": ParameterConstraint(support="supported", type="integer", minimum=1),
            "fps": ParameterConstraint(support="supported", type="number", minimum=1),
        }
        for name, constraint in route_parameters.items():
            parameters.setdefault(name, constraint)
        inputs["last_frame"] = InputConstraint(support="unsupported", max_count=0)
        edit_roles = ("source_video", "video_noise_mask", "audio_noise_mask")
        handler = get_route_handler(state, path)
        if path == "/v1/realtime/video":
            if "image" in inputs:
                image = inputs["image"]
                limit = image_limit or 1
                maximum = min(image.max_count, limit) if image.max_count is not None else limit
                inputs["image"] = image.model_copy(update={"max_count": maximum})
            for role in ("video", "audio", *edit_roles):
                inputs[role] = InputConstraint(support="unsupported", max_count=0)
            continuation = None
        elif getattr(handler, "supports_latent_mask_editing", None) is False:
            for role in edit_roles:
                if role == "source_video" and role in inputs and _supports_video_refinement(handler):
                    continue
                inputs[role] = InputConstraint(support="unsupported", max_count=0)
        if continuation is not None and (
            getattr(handler, "supports_latent_continuation", None) is False or single_api_exposure(state) == "disabled"
        ):
            continuation = continuation.model_copy(update={"support": "unsupported", "continue_into": "unsupported"})
    elif path == "/v1/audio/speech":
        parameters["response_format"] = ParameterConstraint(
            support="supported", type="string", enum=("wav", "pcm", "flac", "mp3", "opus")
        )
        adapter = getattr(getattr(state, "openai_serving_speech", None), "_adapter", None)
        project = getattr(adapter, "get_request_constraints", None)
        if callable(project):
            adapter_request = project()
            inputs.update(adapter_request.inputs)
            parameters.update(adapter_request.parameters)
            request = request.model_copy(update={"required_any_of": adapter_request.required_any_of})
    elif path == "/v1/audio/generate":
        for role in ("audio", "reference_audio", "reference_text", "voice", "image", "video", "instructions"):
            inputs[role] = InputConstraint(support="unsupported", max_count=0)
    return request.model_copy(
        update={"inputs": inputs, "parameters": parameters, "mask": mask, "continuation": continuation}
    )


class OmniServingCapabilities:
    """A deployment projection whose query path has no initialization work."""

    def __init__(
        self,
        app: FastAPI,
        engine_client: object,
        *,
        restrictions: tuple[EndpointRestriction, ...] = (),
        single_api_dependencies: tuple[Callable[..., object], ...] = (),
        standalone_stage: bool = False,
    ) -> None:
        state = app.state
        serving_models = getattr(state, "openai_serving_models", None)
        self._model_ids = tuple(path.name for path in getattr(serving_models, "base_model_paths", ()))
        stages = list(getattr(engine_client, "stage_configs", ()) or ())
        image_stages = get_image_stage_configs(state, engine_client)
        self._stages = _stage_projection(stages)
        engine = getattr(engine_client, "engine", None)
        declaration = getattr(engine, "serving_capabilities", None)
        self._declaration = declaration if isinstance(declaration, ServingCapabilities) else ServingCapabilities()
        count = getattr(state, "api_server_count", None)
        self._scope: Literal["deployment", "worker"] = "deployment" if type(count) is int and count == 1 else "worker"
        observer = getattr(engine_client, "get_execution_state", None)
        self._observer = (
            cast(Callable[[], Awaitable[ExecutionState]], observer)
            if callable(observer) and get_route_handler(state, "/v1/duplex") is None
            else None
        )
        disabled = {
            ("http", method, restriction.capability.path)
            for restriction in restrictions
            for method in restriction.capability.methods
        }
        routes: dict[RouteKey, CapabilityRoute] = {}
        for route in app.routes:
            if isinstance(route, APIRoute):
                keys = [("http", method, route.path) for method in route.methods]
            elif isinstance(route, APIWebSocketRoute):
                keys = [("websocket", "WEBSOCKET", route.path)]
            else:
                continue
            if not route.path.startswith("/v1/"):
                continue
            for transport, method, path in keys:
                key = (transport, method, path)
                exposure = handler_exposure(state, path)
                if path in {"/v1/models", "/v1/omni/capabilities"}:
                    exposure = "enabled"
                if path in {"/v1/images/generations", "/v1/images/edits"}:
                    exposure = "enabled" if image_generation_error(image_stages) is None else "disabled"
                    if getattr(state, "engine_client", None) is None:
                        exposure = "disabled"
                    if path.endswith("/edits") and image_edit_error(image_stages) is not None:
                        exposure = "disabled"
                    if requires_image_chat(image_stages) and get_route_handler(state, "/v1/chat/completions") is None:
                        exposure = "disabled"
                    supported_tasks = getattr(state, "supported_tasks", None)
                    if supported_tasks is None:
                        if exposure == "enabled":
                            exposure = "unknown"
                    elif "x2i" not in supported_tasks:
                        exposure = "disabled"
                if path in {"/v1/videos", "/v1/videos/sync", "/v1/realtime/video"}:
                    handler = get_route_handler(state, path)
                    video_stages = getattr(handler, "_stage_configs", None)
                    if path != "/v1/realtime/video":
                        video_stages = video_stages or getattr(state, "stage_configs", None)
                    video_stages = get_video_stage_configs(video_stages, engine_client)
                    if video_generation_error(video_stages) is not None:
                        exposure = "disabled"
                if path == "/v1/duplex" and duplex_admission_error(state) is not None:
                    exposure = "disabled"
                if path == "/v1/realtime":
                    duplex = get_route_handler(state, "/v1/duplex")
                    realtime = get_route_handler(state, path)
                    ming3 = get_ming3_chat_handler(state)
                    if duplex is None:
                        exposure = "enabled" if realtime is not None or ming3 is not None else "disabled"
                    else:
                        exposure = "unknown"
                dependencies = route.dependant.dependencies
                if any(dependency.call in single_api_dependencies for dependency in dependencies):
                    worker_exposure = single_api_exposure(state)
                    if exposure != "disabled" and worker_exposure != "enabled":
                        exposure = worker_exposure
                if key in disabled or (standalone_stage and route_requires_full_pipeline(path)):
                    exposure = "disabled"
                routes[key] = CapabilityRoute(
                    transport=cast(Literal["http", "websocket"], transport), method=method, path=path, exposure=exposure
                )
        for operation_routes in _OPERATION_ROUTES.values():
            for transport, method, path in operation_routes:
                key = (transport, method, path)
                if key not in routes:
                    routes[key] = CapabilityRoute(
                        transport=cast(Literal["http", "websocket"], transport),
                        method=method,
                        path=path,
                        exposure="disabled",
                    )
        self._routes = routes
        from vllm_omni.diffusion.data import uses_diffusers_adapter
        from vllm_omni.entrypoints.openai.app_state import _get_diffusion_od_config_from_state
        from vllm_omni.entrypoints.openai.images.helpers import _max_edit_input_images_from_config

        diffusion_config = _get_diffusion_od_config_from_state(state, engine_client)
        edit_limit = _max_edit_input_images_from_config(diffusion_config)
        streaming = get_route_handler(state, "/v1/realtime/video")
        realtime_limit = _realtime_image_limit(diffusion_config, getattr(streaming, "_stage_configs", None) or ())
        native_diffusion = not uses_diffusers_adapter(diffusion_config)
        self._engine = engine
        geometry = _initialized_image_geometry(engine)
        self._profiles: dict[OperationId, list[CapabilityInputProfile]] = {}
        for operation_id in OPERATIONS:
            projected = []
            for profile in self._declaration.get(operation_id).profiles:
                references = []
                for key in _OPERATION_ROUTES[operation_id]:
                    route = routes[key]
                    exposure = route.exposure
                    if route.path == "/v1/realtime/video" and {"video", "audio"}.intersection(profile.required_inputs):
                        exposure = "disabled"
                    references.append(
                        CapabilityRouteReference(
                            transport=route.transport,
                            method=route.method,
                            path=route.path,
                            exposure=exposure,
                            request=_route_request(
                                profile,
                                route.path,
                                stage_count=len(image_stages) if route.path.startswith("/v1/images/") else len(stages),
                                state=state,
                                geometry=geometry,
                                image_limit=realtime_limit if route.path == "/v1/realtime/video" else edit_limit,
                                native_diffusion=native_diffusion,
                            ),
                        )
                    )
                projected.append(
                    CapabilityInputProfile(
                        id=profile.id,
                        support=profile.support,
                        required_inputs=list(profile.required_inputs),
                        outputs=list(profile.outputs),
                        routes=references,
                        reason_code=profile.reason_code,
                        constraints=dict(profile.constraints),
                        request=profile.request,
                    )
                )
            self._profiles[operation_id] = projected

    async def get_capabilities(self) -> OmniCapabilitiesResponse:
        now = datetime.now(timezone.utc)
        geometry = _initialized_image_geometry(self._engine)
        execution_state: ExecutionState = "unknown"
        if self._observer is not None:
            try:
                observed = await self._observer()
                if observed in ("unpaused", "paused", "unknown"):
                    execution_state = observed
                else:
                    logger.warning_once("Invalid execution observation; reporting execution.state=unknown.")
            except Exception as exc:
                logger.warning_once(
                    "Execution observation failed (%s); reporting execution.state=unknown.", type(exc).__name__
                )
        execution = CapabilityExecution(state=execution_state, scope=self._scope, observed_at=now)
        operations = {}
        for operation_id in OPERATIONS:
            declaration = self._declaration.get(operation_id)
            routes = [self._routes[key] for key in _OPERATION_ROUTES[operation_id]]
            exposures = {route.exposure for route in routes}
            exposure: Exposure = (
                "enabled" if "enabled" in exposures else "unknown" if "unknown" in exposures else "disabled"
            )
            operations[operation_id] = CapabilityOperation(
                support=declaration.support,
                exposure=exposure,
                reason_code="endpoint_disabled"
                if exposure == "disabled" and declaration.support != "unsupported"
                else declaration.reason_code,
                profiles=[_with_geometry(profile, geometry) for profile in self._profiles[operation_id]],
                execution=execution,
            )
        return OmniCapabilitiesResponse(
            observed_at=now,
            models=[
                CapabilityModel(id=model_id, stage_ids=[stage.id for stage in self._stages], operations=operations)
                for model_id in self._model_ids
            ],
            stages=list(self._stages),
            routes=[self._routes[key] for key in sorted(self._routes)],
        )
