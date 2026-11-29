# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapters between MiniMax H3 conditioning and the Omni stage runner."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from vllm_omni.data_entry_keys import OmniPayloadStruct, to_dict, unflatten_payload
from vllm_omni.diffusion.models.minimax_h3.time_request import MINIMAX_H3_DEFAULT_NUM_INFERENCE_STEPS
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MINIMAX_H3_CONDITION_LABELS_KEY,
    MINIMAX_H3_ENCODER_REQUEST_KEY,
    MINIMAX_H3_PRESENTATION_TASK_KEY,
    MiniMaxH3EncoderConditioning,
)
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import prepare_encoder_inputs
from vllm_omni.model_executor.models.minimax_h3.timeline_guides import MINIMAX_H3_TIMELINE_GUIDES_KEY


def _diffusion_sampling_params(
    sampling_params_list: Sequence[Any],
    *,
    allow_llm_sampling_params: bool = False,
) -> Any:
    """Return the single stage parameter that describes the H3 encode.

    The full pipeline always operates on ``OmniDiffusionSamplingParams``.
    The encoder-only stage served through ``/v1/run`` instead receives a vLLM
    ``SamplingParams`` carrying ``extra_args``. ``prepare_encoder_inputs``
    reads the same attributes from either type, so that shape is accepted only
    when explicitly enabled for the encoder-only path.
    """
    diffusion_params = [
        sampling_params
        for sampling_params in sampling_params_list
        if isinstance(sampling_params, OmniDiffusionSamplingParams)
    ]
    if len(diffusion_params) == 1:
        return diffusion_params[0]
    if allow_llm_sampling_params and not diffusion_params:
        llm_params = [
            params
            for params in sampling_params_list
            if not isinstance(params, OmniDiffusionSamplingParams) and getattr(params, "extra_args", None)
        ]
        if len(llm_params) == 1:
            return llm_params[0]
        raise RuntimeError(
            "MiniMax H3 encoder-only stage requires exactly one LLM sampling parameter "
            "with extra_args, "
            f"got {len(diffusion_params)} OmniDiffusionSamplingParams and {len(llm_params)} "
            "LLM sampling params with extra_args"
        )
    raise RuntimeError(
        "MiniMax H3 encoding requires exactly one OmniDiffusionSamplingParams stage parameter, "
        f"got {len(diffusion_params)}"
    )


def prepare_encoder_prompt(
    prompt: Any,
    sampling_params_list: Sequence[Any],
    *,
    allow_llm_sampling_params: bool = False,
) -> Any:
    """Prepare the H3 encoder request.

    TODO(encoder-stage, keep_steps): CodeVideoModel early-only video
    conditioning needs a SECOND Qwen pass over the same prompt with the video
    reference removed from the presentation (``qwen_videos=[]`` and
    ``condition_labels`` without the ``("video", i)`` entries; prompt text
    unchanged). The result must reach the diffusion stage as
    ``MiniMaxH3EncoderConditioning.base_hidden_states`` /
    ``base_token_tags`` -- the wire fields already exist in
    ``conditioning.py`` and the diffusion stage already consumes them.

    Implementation route: when ``sampling.extra_args["keep_steps"]`` is set
    and the request is task ref2va with image + video references, issue one
    additional encoder-stage request whose ``prepare_encoder_prompt`` output
    omits the video from ``qwen_mm_data`` and ``condition_labels``, then merge
    its hidden states/tags into the encoder output payload under the two
    ``base_*`` keys before the payload is handed to the DiT stage.
    Until this is wired, keep_steps requests that would switch are
    rejected HERE, at intake, so split-stage clients get the 400 without
    paying for the encoder stage; the ``keep_steps == num_inference_steps``
    no-op passes through (the diffusion stage normalizes it away), matching
    the combined deployment's contract. Intake only sees the requested (or
    default) step count: on checkpoints that pin a distilled schedule the
    effective count can be smaller, so a value the diffusion stage would
    treat as a no-op may be conservatively rejected here. The diffusion
    stage owns the authoritative validation either way (requested-step
    consistency, range, and the pinned-schedule rejection). The
    local-text-encoder path (tests/offline) already works end to end via
    ``_prepare_local_conditioning``.
    """
    sampling = _diffusion_sampling_params(
        sampling_params_list,
        allow_llm_sampling_params=allow_llm_sampling_params,
    )
    keep_steps = (getattr(sampling, "extra_args", None) or {}).get("keep_steps")
    if keep_steps is not None:
        num_steps = int(getattr(sampling, "num_inference_steps", None) or MINIMAX_H3_DEFAULT_NUM_INFERENCE_STEPS)
        if type(keep_steps) is not int or not 1 <= keep_steps <= num_steps:
            raise OmniClientError(f"MiniMax H3 keep_steps must be an integer in [1, {num_steps}]")
        if keep_steps != num_steps:
            raise OmniClientError(
                "MiniMax H3 keep_steps is not supported across a separate encoder stage yet; it requires "
                "the diffusion stage's local text encoder (see the TODO in this file)"
            )
    multi_modal_data = prompt.get("multi_modal_data") if isinstance(prompt, Mapping) else None
    if isinstance(multi_modal_data, Mapping) and multi_modal_data.get(MINIMAX_H3_TIMELINE_GUIDES_KEY) is not None:
        raise OmniClientError("MiniMax H3 timeline guides require the media encoder in the diffusion stage")
    prepared = prepare_encoder_inputs(prompt, sampling)
    if isinstance(prompt, str):
        prompt = {"prompt": prompt}
    text = prepared.prompt
    images = prepared.images
    qwen_video_inputs = prepared.qwen_videos
    condition_labels = prepared.condition_labels
    media_input = prepared.media
    task = media_input.task
    transformed = copy.copy(prompt)
    additional_information = dict(prompt.get("additional_information") or {})
    transformed["prompt"] = text
    qwen_mm_data: dict[str, Any] = {}
    if images:
        qwen_mm_data["image"] = images
    if qwen_video_inputs:
        qwen_mm_data["video"] = qwen_video_inputs
    transformed["multi_modal_data"] = qwen_mm_data or None

    mm_processor_kwargs = dict(prompt.get("mm_processor_kwargs") or {})
    mm_processor_kwargs[MINIMAX_H3_PRESENTATION_TASK_KEY] = task
    mm_processor_kwargs[MINIMAX_H3_CONDITION_LABELS_KEY] = condition_labels
    media_tensors = media_input.to_mm_tensors()
    transformed["mm_processor_kwargs"] = mm_processor_kwargs

    hidden_states = dict(additional_information.get("hidden_states") or {})
    hidden_states["layers"] = dict(enumerate(media_tensors))
    additional_information["hidden_states"] = hidden_states
    meta = dict(additional_information.get("meta") or {})
    meta[MINIMAX_H3_ENCODER_REQUEST_KEY] = media_input.to_metadata()
    additional_information["meta"] = meta
    transformed["additional_information"] = additional_information
    return transformed


def prepare_encoder_prompt_for_s0_only(prompt: Any, sampling_params_list: Sequence[Any]) -> Any:
    """Stage-0 prompt transform for the encoder-only pipeline on ``/v1/run``.

    This is the only MiniMax H3 path that may receive a plain LLM sampling
    parameter; the shared two-stage pipeline keeps the strict diffusion-param
    contract.
    """
    return prepare_encoder_prompt(
        prompt,
        sampling_params_list,
        allow_llm_sampling_params=True,
    )


def _original_prompt(prompt: Any) -> dict[str, Any]:
    if isinstance(prompt, list):
        prompt = prompt[0] if prompt else {}
    if isinstance(prompt, dict):
        return copy.copy(prompt)
    if isinstance(prompt, str):
        return {"prompt": prompt}
    raise TypeError(f"invalid MiniMax H3 prompt type {type(prompt)!r}")


def prepare_encoder_prompt_with_decoder(prompt: Any, sampling_params_list: Sequence[Any]) -> Any:
    # DiT sampling params determine input dimensions; the trailing params belong to the decoder.
    return prepare_encoder_prompt(prompt, sampling_params_list[:2])


def _global_request_id(prompt: Mapping[str, Any]) -> str | None:
    additional_information = prompt.get("additional_information")
    if not isinstance(additional_information, Mapping):
        return None
    value = additional_information.get("global_request_id")
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return str(value) if value is not None else None


def _encoder_conditioning(payload: Any) -> MiniMaxH3EncoderConditioning:
    if isinstance(payload, OmniPayloadStruct):
        payload = to_dict(payload)
    if not isinstance(payload, Mapping):
        raise RuntimeError("MiniMax H3 encoder returned no conditioning payload")
    try:
        return MiniMaxH3EncoderConditioning.from_omni_payload(unflatten_payload(dict(payload)))
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc


def encoder2diffusion_full_payload(
    *,
    pooling_output: Any = None,
    **kwargs: Any,
) -> dict[str, Any] | None:
    """Pack all three encoder components for direct worker-to-worker transfer.

    Returning the diffusion-ready structure here keeps the DiT worker free of
    any H3-specific unpacking: the generic receive path merges this dict into
    the request's ``additional_information``.
    """
    del kwargs
    if pooling_output is None:
        return None
    return {"encoder_output": _encoder_conditioning(pooling_output).to_omni_payload()}


def encoder2diffusion(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
    streaming_context: Any | None = None,
) -> dict[str, Any] | None:
    """Reuse the encoder handoff for all three H3 encoder components."""
    del requires_multimodal_data, streaming_context
    if not source_outputs:
        return None
    if len(source_outputs) != 1:
        raise RuntimeError(f"MiniMax H3 DiT requires exactly one encoder source, got {len(source_outputs)}")
    if not getattr(source_outputs[0], "finished", True):
        return None

    diffusion_prompt = _original_prompt(prompt)
    source_output = source_outputs[0]
    source_request_id = getattr(source_output, "request_id", None)
    expected_request_id = _global_request_id(diffusion_prompt)
    if (
        source_request_id is not None
        and expected_request_id is not None
        and str(source_request_id) != expected_request_id
    ):
        raise RuntimeError(
            "MiniMax H3 encoder request ID does not match the diffusion request: "
            f"source={source_request_id!r}, expected={expected_request_id!r}"
        )

    outputs = getattr(source_output, "outputs", None)
    if not isinstance(outputs, list) or len(outputs) != 1:
        output_count = len(outputs) if isinstance(outputs, list) else 0
        raise RuntimeError(f"MiniMax H3 encoder must return exactly one completion, got {output_count}")
    payload = getattr(outputs[0], "multimodal_output", None)
    # Successful connector sends omit the inline payload. The diffusion runner
    # merges encoder_output before forward; original media still needs cleanup.
    conditioning = _encoder_conditioning(payload) if payload is not None else None

    additional_information = dict(diffusion_prompt.get("additional_information") or {})
    hidden_states = dict(additional_information.get("hidden_states") or {})
    hidden_states.pop("layers", None)
    if hidden_states:
        additional_information["hidden_states"] = hidden_states
    else:
        additional_information.pop("hidden_states", None)
    meta = dict(additional_information.get("meta") or {})
    meta.pop(MINIMAX_H3_ENCODER_REQUEST_KEY, None)
    if meta:
        additional_information["meta"] = meta
    else:
        additional_information.pop("meta", None)
    if conditioning is not None:
        additional_information["encoder_output"] = conditioning.to_omni_payload()
    diffusion_prompt["additional_information"] = additional_information
    diffusion_prompt["multi_modal_data"] = None
    diffusion_prompt.pop("model_intermediate_buffer", None)
    return diffusion_prompt


def diffusion2decoder(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
    streaming_context: Any | None = None,
) -> dict[str, Any] | None:
    del requires_multimodal_data, streaming_context
    if not source_outputs:
        return None
    if len(source_outputs) != 1:
        raise RuntimeError(f"MiniMax H3 decoder requires exactly one DiT source, got {len(source_outputs)}")
    source = source_outputs[0]
    if not source.finished:
        return None
    decoder_prompt = _original_prompt(prompt)
    expected_request_id = _global_request_id(decoder_prompt)
    if expected_request_id is not None and source.request_id != expected_request_id:
        raise RuntimeError("MiniMax H3 DiT request ID does not match the decoder request")
    latents = source.latents
    metadata = (source.multimodal_output or {}).get("metadata", {})
    options = metadata.get("minimax_h3_decode")
    if not isinstance(latents, Mapping) or not isinstance(options, Mapping):
        raise RuntimeError("MiniMax H3 DiT returned no decoder latent payload")
    payload = {**options, "video_latents": latents["video"], "audio_latents": latents["audio"]}
    # DiT has consumed source media and conditioning; pass only latents and decode options.
    additional_information: dict[str, Any] = {"minimax_h3_decode": payload}
    if expected_request_id is not None:
        additional_information["global_request_id"] = expected_request_id
    decoder_prompt["additional_information"] = additional_information
    decoder_prompt["multi_modal_data"] = None
    decoder_prompt.pop("model_intermediate_buffer", None)
    return decoder_prompt
