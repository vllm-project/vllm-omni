# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy
import time
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import TYPE_CHECKING, Any, cast

import pybase64 as base64
import torch
from fastapi import Request
from openai.types.chat.chat_completion_audio import ChatCompletionAudio as OpenAIChatCompletionAudio
from PIL import Image
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.logger import init_logger
from vllm.multimodal.image import open_image

from vllm_omni.diffusion.utils.param_utils import apply_declared_extra_args, ar_grid_max_tokens
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai.diffusion_request_utils import apply_normalized_diffusion_request_extra_args
from vllm_omni.entrypoints.openai.image_api_utils import encode_image_base64, validate_layered_layers
from vllm_omni.entrypoints.openai.protocol.audio import AudioResponse, CreateAudio
from vllm_omni.entrypoints.openai.protocol.chat_completion import OmniChatCompletionRequest, OmniChatCompletionResponse
from vllm_omni.entrypoints.openai.stage_params import (
    build_stage_sampling_params_list,
    get_default_sampling_params_list,
    resolve_diffusion_sampling_params,
)
from vllm_omni.entrypoints.openai.utils import get_stage_type, is_image_generation_stage, parse_lora_requests
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt
from vllm_omni.model_extras import build_text_to_image_prompt, should_init_extra_args_for_non_diffusion_stages

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

logger = init_logger(__name__)


def build_multistage_generation_inputs(
    serving: "OmniOpenAIServingChat",
    *,
    engine: AsyncOmni,
    prompt: str,
    extra_body: dict[str, Any],
    reference_images: list[Image.Image],
    gen_params: OmniDiffusionSamplingParams,
    tokenizer: Any = None,
) -> tuple[OmniTextPrompt, list[Any]]:
    """Build the shared multistage generation prompt and stage params.

    ``gen_params`` carries request-scoped overrides parsed by
    ``_prepare_diffusion_image_request`` (including resolved dimensions and
    validated LoRA requests); optional ``None``-default overrides also fall
    back to ``extra_body`` for direct callers.
    """
    stage_configs = getattr(engine, "stage_configs", None) or []
    default_params_list = get_default_sampling_params_list(engine)

    height = gen_params.height
    width = gen_params.width
    seed = gen_params.seed
    generator_device = (
        gen_params.generator_device if gen_params.generator_device is not None else extra_body.get("generator_device")
    )
    num_outputs_per_prompt = extra_body.get("num_outputs_per_prompt")
    num_inference_steps = (
        gen_params.num_inference_steps
        if gen_params.num_inference_steps is not None
        else extra_body.get("num_inference_steps")
    )
    quality = gen_params.quality if gen_params.quality is not None else extra_body.get("quality")
    guidance_scale = (
        gen_params.guidance_scale if gen_params.guidance_scale is not None else extra_body.get("guidance_scale")
    )
    true_cfg_scale = (
        gen_params.true_cfg_scale
        if gen_params.true_cfg_scale is not None
        else extra_body.get("true_cfg_scale", extra_body.get("cfg_scale"))
    )
    negative_prompt = extra_body.get("negative_prompt")
    num_frames = extra_body.get("num_frames")
    guidance_scale_2 = (
        gen_params.guidance_scale_2 if gen_params.guidance_scale_2 is not None else extra_body.get("guidance_scale_2")
    )
    strength = gen_params.strength if gen_params.strength is not None else extra_body.get("strength")
    sigmas = gen_params.sigmas if gen_params.sigmas is not None else extra_body.get("sigmas")
    layers = extra_body.get("layers")
    resolution = extra_body.get("resolution")
    bot_task = extra_body.get("bot_task")
    use_system_prompt = extra_body.get("use_system_prompt") or extra_body.get("sys_type")
    custom_system_prompt = extra_body.get("system_prompt")

    engine_prompt_data: dict[str, Any] | None = None
    modalities = ["image"]
    if reference_images:
        if len(reference_images) == 1:
            engine_prompt_data = {"img2img": reference_images[0]}
            modalities = ["img2img"]
        else:
            engine_prompt_data = {"image": reference_images}

    ar_prompt_info: dict[str, Any] | None = None
    model_class_name = serving._resolve_multistage_model_class_name(engine)
    # Topology-independent: dispatch is by resolved model class, not by
    # stage_type. The registry returns the prompt untouched for models
    # without a text_to_image_prompt_builder, and #7134 migrates
    # MammothModa2's DiT to a classical "diffusion" stage while still
    # needing this AR envelope, so gating on "no diffusion stage present"
    # would silently skip the builder after that migration.
    if (
        model_class_name is not None
        and not reference_images
        and bot_task is None
        and use_system_prompt is None
        and custom_system_prompt is None
    ):
        model_t2i_prompt = build_text_to_image_prompt(
            model_class_name,
            {"prompt": prompt, "negative_prompt": negative_prompt},
            height=height,
            width=width,
        )
        if model_t2i_prompt is not None and model_t2i_prompt.get("prompt") != prompt:
            prompt = model_t2i_prompt["prompt"]
            ar_prompt_info = model_t2i_prompt.get("additional_information")

    prompt_token_ids: list[int] | None = None
    system_prompt_type: str | None = None
    build_kwargs: dict[str, Any] = {}
    ar_stop_token_ids: list[int] | None = None

    if bot_task is not None or use_system_prompt is not None or custom_system_prompt is not None:
        from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import (
            build_prompt,
            build_prompt_tokens,
            resolve_stop_token_ids,
        )

        build_kwargs = {
            "task": "it2i" if reference_images else "t2i",
            "sys_type": use_system_prompt,
            "custom_system_prompt": custom_system_prompt,
            "num_images": len(reference_images) if reference_images else 1,
        }

        if bot_task is not None:
            build_kwargs["bot_task"] = bot_task
        elif "bot_task" in extra_body:
            # Explicit None from the caller is plain-mode; omitted lets
            # each task fall back to its default trigger.
            build_kwargs["bot_task"] = extra_body["bot_task"]
        if tokenizer is not None:
            # Feed segment-tokenized prompt_token_ids so AR matches HF
            # apply_chat_template byte-for-byte (engine BPE would merge
            # across template boundaries, e.g. "。\n\n" -> single id).
            result = build_prompt_tokens(prompt, tokenizer, **build_kwargs)
            prompt_token_ids = result.token_ids
            system_prompt_type = result.system_prompt_type
        else:
            prompt = build_prompt(prompt, **build_kwargs)
        if reference_images and len(reference_images) == 1:
            engine_prompt_data = {"image": reference_images[0]}
            modalities = ["image"]

        ar_task = "it2i" if reference_images else "t2i"
        # ar_image_size: None -> need_ratio=True (AR predicts ratio);
        # explicit size -> need_ratio=False (AR stops at terminator).
        ar_image_size: str | None = None
        if height is not None and width is not None:
            ar_image_size = f"{width}x{height}"
        # Reuse build_kwargs's own (possibly-omitted) "bot_task" entry rather
        # than the raw outer `bot_task` variable: build_prompt_tokens/build_prompt
        # above default an omitted bot_task per-task (e.g. "think" for t2i), and
        # resolve_stop_token_ids must normalize from that same omitted-or-not
        # starting point to agree on which stop tokens apply -- passing the raw
        # `bot_task` (still None when omitted) made the two calls disagree.
        ar_stop_kwargs: dict[str, Any] = {}
        if "bot_task" in build_kwargs:
            ar_stop_kwargs["bot_task"] = build_kwargs["bot_task"]
        ar_stop_token_ids = resolve_stop_token_ids(
            task=ar_task,
            tokenizer=tokenizer,
            image_size=ar_image_size,
            **ar_stop_kwargs,
        )

    engine_prompt: OmniTextPrompt = OmniTextPrompt(prompt=prompt)
    if prompt_token_ids is not None:
        engine_prompt["prompt_token_ids"] = prompt_token_ids
    if system_prompt_type is not None:
        engine_prompt["use_system_prompt"] = system_prompt_type
    # DiT's get_system_prompt(use_system_prompt, "image", system_prompt) reads
    # this; omitting it makes sys_type=custom yield an empty DiT prefix.
    if custom_system_prompt is not None:
        engine_prompt["system_prompt"] = custom_system_prompt
    engine_prompt["modalities"] = modalities
    if negative_prompt is not None:
        engine_prompt["negative_prompt"] = negative_prompt
    if ar_prompt_info is not None:
        engine_prompt["additional_information"] = ar_prompt_info

    mm_processor_kwargs: dict[str, Any] = {}
    if height is not None:
        mm_processor_kwargs["target_h"] = height
    if width is not None:
        mm_processor_kwargs["target_w"] = width
    if seed is not None and engine_prompt_data is not None:
        mm_processor_kwargs["vae_generator_seed"] = int(seed)
    # Always pass the output modalities to the MM processor, as the chat
    # image-generation path does, so model-specific processors (e.g.
    # Ming-Image) can detect image-generation requests and apply their
    # image-generation template. This must not depend on size or seed:
    # /v1/images/generations without ``size`` and /v1/images/edits with
    # ``size=auto`` carry neither.
    mm_processor_kwargs["modalities"] = list(modalities)
    engine_prompt["mm_processor_kwargs"] = mm_processor_kwargs
    if engine_prompt_data is not None:
        engine_prompt["multi_modal_data"] = engine_prompt_data

    comprehension_idx = serving._find_comprehension_stage_index(stage_configs)

    sampling_params_list = build_stage_sampling_params_list(
        stage_configs,
        default_params_list,
        diffusion_params=gen_params,
    )
    for idx, stage_cfg in enumerate(stage_configs):
        stage_type = get_stage_type(stage_cfg)
        default_stage_params = sampling_params_list[idx]

        # AR stop tokens: use stage_type=="llm" instead of comprehension_idx
        # (None for DictConfig where is_comprehension is nested in engine_args).
        if stage_type == "llm" and ar_stop_token_ids is not None:
            setattr(default_stage_params, "stop_token_ids", ar_stop_token_ids)

        # A prompt-grid budget (below) is request-specific; the builder
        # cap later in this iteration only applies when it did not fire.
        ar_budget_applied = False
        if stage_type == "llm" and idx == 0 and ar_prompt_info is not None:
            if should_init_extra_args_for_non_diffusion_stages(model_class_name):
                extra_args = getattr(default_stage_params, "extra_args", None)
                if extra_args is None:
                    extra_args = {}
                    default_stage_params.extra_args = extra_args
                apply_declared_extra_args(
                    default_stage_params,
                    serving._get_diffusion_extra_body_params(),
                    extra_body,
                )
                seed_for_ar = extra_body.get("seed")
                if seed_for_ar is not None and hasattr(default_stage_params, "seed"):
                    default_stage_params.seed = seed_for_ar
            ar_width = int((ar_prompt_info.get("ar_width") or [0])[0])
            ar_height = int((ar_prompt_info.get("ar_height") or [0])[0])
            ar_grid_budget = ar_grid_max_tokens(ar_width, ar_height)
            if ar_grid_budget is not None and hasattr(default_stage_params, "max_tokens"):
                default_stage_params.max_tokens = ar_grid_budget
                ar_budget_applied = True

        # GLM-Image-style AR stages stop at the grid's exact token budget
        # instead of running every request to the deploy-YAML max_tokens
        # ceiling (see _cap_ar_stage_max_tokens). Skipped when the
        # prompt-grid budget above already set one.
        if not ar_budget_applied:
            serving._cap_ar_stage_max_tokens(
                engine,
                sampling_params_list,
                idx if stage_type == "llm" and idx == 0 else None,
                height,
                width,
                is_i2i=bool(reference_images),
            )

        if (
            comprehension_idx is not None
            and idx == comprehension_idx
            and seed is not None
            and hasattr(default_stage_params, "seed")
        ):
            default_stage_params.seed = seed

        # Inject target_h/w into AR stage for M-RoPE position pre-computation
        # (e.g. GLM-Image). max_tokens comes from deploy YAML.
        if comprehension_idx is not None and idx == comprehension_idx and height is not None and width is not None:
            extra_args = getattr(default_stage_params, "extra_args", None)
            if extra_args is None:
                extra_args = {}
                default_stage_params.extra_args = extra_args
            extra_args["target_h"] = int(height)
            extra_args["target_w"] = int(width)

        if stage_type == "diffusion":
            serving._set_if_supported(
                default_stage_params,
                height=height,
                width=width,
                seed=seed,
                generator_device=generator_device,
                num_outputs_per_prompt=num_outputs_per_prompt,
                quality=quality,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                true_cfg_scale=true_cfg_scale,
                num_frames=num_frames,
                strength=strength,
                sigmas=copy.copy(sigmas) if sigmas is not None else None,
                guidance_scale_2=guidance_scale_2,
                layers=layers,
                resolution=resolution,
            )
            apply_declared_extra_args(
                default_stage_params,
                serving._get_diffusion_extra_body_params(),
                extra_body,
            )
            if gen_params.lora_request is not None:
                default_stage_params.lora_request = copy.deepcopy(gen_params.lora_request)
                default_stage_params.lora_scale = copy.copy(gen_params.lora_scale)
        elif stage_type == "llm" and idx > 0 and is_image_generation_stage(stage_cfg):
            if num_outputs_per_prompt is not None and num_outputs_per_prompt > 1:
                raise ValueError(
                    "n > 1 is not supported for image generation stages "
                    "served on the LLM path; each request produces "
                    "exactly one image"
                )
            serving._set_if_supported(
                default_stage_params,
                height=height,
                width=width,
                seed=seed,
                generator_device=generator_device,
            )
            apply_declared_extra_args(
                default_stage_params,
                serving._get_diffusion_extra_body_params(),
                extra_body,
            )

    return engine_prompt, sampling_params_list


async def create_diffusion_chat_completion(
    serving: "OmniOpenAIServingChat",
    request: ChatCompletionRequest,
    normalized_extra_args: dict[str, object],
    diffusion_request_args: dict[str, Any],
    raw_request: Request | None = None,
) -> ChatCompletionResponse | ErrorResponse:
    """Generate images via chat completion interface for diffusion models.

    Args:
        request: Chat completion request
        normalized_extra_args: Validated model-specific request arguments
        diffusion_request_args: Compatibility arguments plus validated common root fields
        raw_request: Raw FastAPI request object

    Returns:
        ChatCompletionResponse with generated images or ErrorResponse
    """
    try:
        request_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created_time = int(time.time())

        # Convert messages to dict format
        messages = []
        for msg in request.messages:
            if hasattr(msg, "model_dump"):
                messages.append(msg.model_dump())
            elif isinstance(msg, dict):
                messages.append(msg)
            else:
                messages.append({"role": getattr(msg, "role", "user"), "content": getattr(msg, "content", "")})

        # Extract prompt and multimodal inputs from messages
        prompt, reference_images, reference_videos, reference_audios = serving._extract_diffusion_prompt_and_media(
            messages
        )

        # Reference: text_to_image.py and text_to_video.py for supported parameters
        extra_body = diffusion_request_args

        # Parse size if provided (supports "1024x1024" format)
        height, width = serving._resolve_height_width_from_extra_body(extra_body)

        # Get request parameters from extra_body.
        # Avoid hardcoded defaults here — let each pipeline's forward()
        # method apply its own model-specific default when the user does
        # not provide a value.
        num_inference_steps = extra_body.get("num_inference_steps")
        quality = extra_body.get("quality")
        guidance_scale = extra_body.get("guidance_scale")
        true_cfg_scale = extra_body.get("true_cfg_scale")
        seed = extra_body.get("seed")
        if seed is None:
            seed = getattr(request, "seed", None)
        negative_prompt = extra_body.get("negative_prompt")

        # Text-to-video parameters (ref: text_to_video.py)
        num_frames = extra_body.get("num_frames")
        guidance_scale_2 = extra_body.get("guidance_scale_2")
        lora_body = extra_body.get("lora")

        # Qwen-Image-Layered parameters
        layers = extra_body.get("layers")
        resolution = extra_body.get("resolution")
        try:
            layers = validate_layered_layers(layers)
            lora_reqs, lora_scales = parse_lora_requests(lora_body)
        except ValueError as exc:
            return serving._create_error_response(str(exc), status_code=400)

        logger.info(
            "Diffusion chat request %s: ref_images=%d, params=%s",
            request_id,
            len(reference_images),
            {key: value for key, value in extra_body.items() if value is not None},
        )
        _rl = getattr(serving, "request_logger", None)
        if _rl:
            base_len = len(f"Diffusion chat request {request_id}: prompt=")
            raw_max = getattr(_rl, "max_log_len", None)
            cap = raw_max if isinstance(raw_max, int) else 200
            text = prompt[: max(cap - base_len, 0)]
            logger.debug("Diffusion chat request %s: prompt=%r", request_id, text)

        # Decode reference images if provided
        pil_images: list[Image.Image] = []
        for img_b64 in reference_images:
            try:
                img_bytes = base64.b64decode(img_b64)
                pil_images.append(open_image(BytesIO(img_bytes)))
            except Exception as e:
                logger.warning("Failed to decode reference image: %s", e)

        # Build generation kwargs
        gen_prompt: OmniTextPrompt = OmniTextPrompt(
            prompt=prompt,
            modalities=["image"],
        )
        if negative_prompt is not None:
            gen_prompt["negative_prompt"] = negative_prompt
        diffusion_engine = cast(AsyncOmni, serving._diffusion_engine)
        stage_configs = list(getattr(diffusion_engine, "stage_configs", []) or [])
        default_sampling_params_list = get_default_sampling_params_list(diffusion_engine)
        sampling_params_list = build_stage_sampling_params_list(
            stage_configs,
            default_sampling_params_list,
            diffusion_params=OmniDiffusionSamplingParams(),
        )
        if not sampling_params_list:
            sampling_params_list = [resolve_diffusion_sampling_params(default_sampling_params_list)]
        for gen_params in sampling_params_list:
            if not isinstance(gen_params, OmniDiffusionSamplingParams):
                continue
            serving._set_if_supported(
                gen_params,
                height=height,
                width=width,
                num_outputs_per_prompt=extra_body.get("num_outputs_per_prompt"),
                seed=seed,
            )

            # Only override defaults when the user explicitly provides values
            if num_inference_steps is not None:
                gen_params.num_inference_steps = num_inference_steps
            if quality is not None:
                gen_params.quality = quality
            if guidance_scale is not None:
                gen_params.guidance_scale = guidance_scale
            if true_cfg_scale is not None:
                gen_params.true_cfg_scale = true_cfg_scale
            apply_normalized_diffusion_request_extra_args(gen_params, normalized_extra_args)
            if num_frames is not None:
                gen_params.num_frames = num_frames
            if guidance_scale_2 is not None:
                gen_params.guidance_scale_2 = guidance_scale_2
            if layers is not None:
                gen_params.layers = layers
            if resolution is not None:
                gen_params.resolution = resolution

            if lora_reqs is not None and lora_scales is not None:
                gen_params.lora_request = copy.deepcopy(lora_reqs)
                gen_params.lora_scale = copy.copy(lora_scales)

            if reference_videos:
                gen_params.extra_args["video_path"] = reference_videos[0]
            if reference_audios:
                gen_params.extra_args["audio_path"] = reference_audios[0]

        # Route text modality for single-stage diffusion (img2text / text2text)
        requested_modalities = extra_body.get("modalities") or []
        is_text_request = "text" in requested_modalities

        if is_text_request:
            gen_prompt["modalities"] = ["text"]

        # Add reference image if provided (from messages content)
        if pil_images:
            if len(pil_images) == 1:
                gen_prompt["multi_modal_data"] = {}
                gen_prompt["multi_modal_data"]["image"] = pil_images[0]
            else:
                od_config = getattr(serving._diffusion_engine, "od_config", None)
                supports_multimodal_inputs = getattr(od_config, "supports_multimodal_inputs", False)
                if od_config is None:
                    # TODO: entry is asyncOmni. We hack the od config here.
                    supports_multimodal_inputs = True
                if supports_multimodal_inputs:
                    gen_prompt["multi_modal_data"] = {}
                    gen_prompt["multi_modal_data"]["image"] = pil_images
                else:
                    return serving._create_error_response(
                        "Multiple input images are not supported by the current diffusion model. "
                        "For multi-image editing, start the server with Qwen-Image-Edit-2509 "
                        "and send multiple images in the user message content.",
                        status_code=400,
                    )

        result = None
        async for output in diffusion_engine.generate(
            prompt=gen_prompt,
            sampling_params_list=sampling_params_list,
            request_id=request_id,
            watermarking=request.watermarking,
        ):
            result = output
        if result is None:
            return serving._create_error_response("No output generated from AsyncOmni")

        # Text output path (img2text / text2text)
        if is_text_request and result.final_output_type == "text":
            text_body = serving._get_diffusion_text_output(result)
            message = ChatMessage(role="assistant", content=text_body)
            choice = ChatCompletionResponseChoice(
                index=0,
                message=message,
                finish_reason="stop",
                logprobs=None,
                stop_reason=None,
            )
            response = OmniChatCompletionResponse(
                id=request_id,
                created=created_time,
                model=serving._diffusion_model_name,
                choices=[choice],
                usage=UsageInfo(
                    prompt_tokens=len(prompt.split()),
                    completion_tokens=len(text_body.split()),
                    total_tokens=len(prompt.split()) + len(text_body.split()),
                ),
                metrics=serving._get_diffusion_extra_output_params(result),
            )
            logger.info(
                "Diffusion chat completed for request %s: text output (%d chars)",
                request_id,
                len(text_body),
            )
            return response

        # Image output path (text2img / img2img)
        final_output_type = getattr(result, "final_output_type", "image")
        images = getattr(result, "images", [])
        multimodal_output = getattr(result, "multimodal_output", {}) or {}
        stage_durations = result.stage_durations
        peak_memory_mb = result.peak_memory_mb

        if final_output_type == "audio":
            sample_rate = 48000
            for key in ("audio_sample_rate", "sample_rate", "sampling_rate", "sr"):
                raw_rate = multimodal_output.get(key)
                try:
                    if raw_rate is not None:
                        sample_rate = int(raw_rate)
                        break
                except (TypeError, ValueError):
                    pass

            audio_payload = multimodal_output.get("audio")
            if isinstance(audio_payload, list):
                if len(audio_payload) == 0:
                    audio_payload = None
                elif len(audio_payload) == 1:
                    audio_payload = audio_payload[0]
            if audio_payload is None:
                return serving._create_error_response("Audio generation completed but no audio was produced.")

            if isinstance(audio_payload, torch.Tensor):
                audio_tensor = audio_payload.detach().cpu().float()
            else:
                audio_tensor = torch.as_tensor(audio_payload).detach().cpu().float()
            # Pipelines deliver audio as (C, T), (T,), or (B, C, T) in channels-first
            # convention (torch default). Drop a leading batch dim, then transpose to
            # (T, C) for soundfile / CreateAudio. Flattening here would corrupt stereo.
            if audio_tensor.ndim == 3:
                audio_tensor = audio_tensor[0]
            if audio_tensor.ndim == 2:
                audio_tensor = audio_tensor.transpose(0, 1).contiguous()
            elif audio_tensor.ndim > 3:
                raise ValueError(f"Unexpected audio tensor rank {audio_tensor.ndim}; expected 1-3 dims.")
            audio_array = audio_tensor.numpy()

            audio_format = serving._resolve_audio_format(request)
            if isinstance(audio_format, ErrorResponse):
                return audio_format

            audio_obj = CreateAudio(
                audio_tensor=audio_array,
                sample_rate=sample_rate,
                response_format=audio_format,
                speed=1.0,
                base64_encode=True,
            )
            audio_response: AudioResponse = serving.create_audio(audio_obj)
            audio_base64 = audio_response.audio_data
            audio_id = f"audio-{uuid.uuid4().hex[:16]}"
            expires_at = int((datetime.now(timezone.utc) + timedelta(hours=24)).timestamp())
            message = ChatMessage(
                role="assistant",
                audio=OpenAIChatCompletionAudio(
                    id=audio_id,
                    data=audio_base64,
                    expires_at=expires_at,
                    transcript="",
                ),
            )
        else:
            # Convert images to base64 content
            image_contents: list[dict[str, Any]] = []
            flat_images = []
            for item in images:
                if isinstance(item, list):
                    flat_images.extend(item)
                else:
                    flat_images.append(item)

            output_compression = request.output_compression if isinstance(request, OmniChatCompletionRequest) else None
            for img in flat_images:
                img_base64 = encode_image_base64(img, output_compression=output_compression)
                image_contents.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}",
                        },
                        "stage_durations": stage_durations,
                        "peak_memory_mb": peak_memory_mb,
                    }
                )

            # Build response
            content: str | list[dict[str, Any]]
            if not image_contents:
                content = "Image generation completed but no images were produced."
            else:
                content = image_contents

            # Use model_construct to bypass validation for multimodal content
            # (ChatMessage.content only accepts str, but we need list for images)
            # Then use object.__setattr__ to directly set the field, bypassing Pydantic's type checking
            import warnings as warnings_module

            with warnings_module.catch_warnings():
                warnings_module.filterwarnings("ignore", category=UserWarning, module="pydantic")
                message = ChatMessage.model_construct(role="assistant")
                object.__setattr__(message, "content", content)
                # Mark content as set in fields_set to ensure proper serialization
                if hasattr(message, "__pydantic_fields_set__"):
                    message.__pydantic_fields_set__.add("content")
        choice = ChatCompletionResponseChoice.model_construct(
            index=0,
            message=message,
            finish_reason="stop",
            logprobs=None,
            stop_reason=None,
        )

        response = OmniChatCompletionResponse(
            id=request_id,
            created=created_time,
            model=serving._diffusion_model_name,
            choices=[choice],
            usage=UsageInfo(
                prompt_tokens=len(prompt.split()),
                completion_tokens=1,
                total_tokens=len(prompt.split()) + 1,
            ),
            metrics=serving._get_diffusion_extra_output_params(result),
        )

        logger.info(
            "Diffusion chat completed for request %s: output_type=%s, image_count=%d",
            request_id,
            final_output_type,
            len(images),
        )

        return response

    except OmniClientError as e:
        logger.info("Client error during diffusion chat completion: %s", e)
        return serving._create_error_response(
            e.message,
            err_type=e.error_type,
            status_code=e.status_code,
        )
    except Exception as e:
        logger.exception("Diffusion chat completion failed: %s", e)
        return serving._create_error_response(
            f"Image generation failed: {str(e)}",
            status_code=500,
        )
