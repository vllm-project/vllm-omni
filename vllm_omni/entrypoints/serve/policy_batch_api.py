# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Batch policy inference and π0.5 Flow-SDE traces for RLinf."""

from __future__ import annotations

import uuid
from http import HTTPStatus
from typing import Any

import msgpack
import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from vllm_omni.diffusion.models.pi.common.pipeline import resolve_num_inference_steps
from vllm_omni.diffusion.utils.pipeline_utils import resolve_pipeline_cls
from vllm_omni.entrypoints.client_request_state import PolicyVersionBinding
from vllm_omni.errors import WeightUpdateConflictError, WeightUpdateUnavailableError
from vllm_omni.inputs.data import (
    OmniDiffusionSamplingParams,
)

router = APIRouter()


def _get_engine_client(request: Request):
    return request.app.state.engine_client


def _pack_tensor(arr: Any) -> dict[str, Any]:
    """Encode a torch.Tensor or np.ndarray into a compact msgpack-safe dict."""
    if isinstance(arr, torch.Tensor):
        np_arr = arr.detach().cpu().contiguous().numpy()
    else:
        np_arr = np.ascontiguousarray(arr)
    return {
        "__tensor__": True,
        "dtype": str(np_arr.dtype),
        "shape": list(np_arr.shape),
        "data": np_arr.tobytes(),
    }


def _unpack_tensor(obj: Any) -> Any:
    """Recursively decode ``__tensor__`` dicts back into numpy arrays."""
    if isinstance(obj, dict):
        if obj.get("__tensor__"):
            dtype = np.dtype(obj["dtype"])
            if dtype.kind not in "biuf":
                raise ValueError("Expected a numeric tensor")
            arr = np.frombuffer(obj["data"], dtype=dtype).reshape(obj["shape"])
            return arr.copy()
        return {k: _unpack_tensor(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack_tensor(v) for v in obj]
    return obj


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _encode_response(payload: dict[str, Any], use_msgpack: bool, status_code: int = 200) -> Response:
    if use_msgpack:

        def _default(x: Any) -> Any:
            if isinstance(x, (torch.Tensor, np.ndarray)):
                return _pack_tensor(x)
            raise TypeError(f"Unsupported msgpack type: {type(x)}")

        body = msgpack.packb(payload, default=_default, use_bin_type=True)
        return Response(content=body, status_code=status_code, media_type="application/msgpack")
    return JSONResponse(content=_to_jsonable(payload), status_code=status_code)


async def _policy_pipeline(engine, *, tensor_inputs: bool = False) -> tuple[type | None, dict]:
    config = engine.get_diffusion_od_config()
    pipeline = resolve_pipeline_cls(config) if config is not None else None
    inputs = vars(pipeline).get("policy_rollout_inputs") if pipeline else None
    if pipeline is None or not inputs:
        return None, {}
    if not hasattr(pipeline, "policy_rollout_spec") or ("preprocessed" in inputs and not tensor_inputs):
        return pipeline, {}
    spec = await engine.get_policy_rollout_spec()
    return (pipeline, spec) if spec is not None else (None, {})


@router.get("/v1/rl/capabilities")
async def get_rl_capabilities(request: Request):
    engine = _get_engine_client(request)
    pipeline, _ = await _policy_pipeline(engine)
    inputs = getattr(pipeline, "policy_rollout_inputs", ())
    return JSONResponse(
        content={
            "schema_version": "rlinf-rollout/v1",
            "endpoints": ["/v1/realtime/batch_step"] if inputs else [],
            "modes": ["policy_inference"] if inputs else [],
            "eval": bool(inputs),
            "train_trace": "trace" in inputs,
            "weight_reload": bool(
                inputs and getattr(pipeline, "supports_weight_reload", False) and engine.weight_transfer_enabled
            ),
            "weight_version": await engine.get_weight_version(),
            "response_transports": ["msgpack", "json"],
        }
    )


async def _decode_batch_body(request: Request) -> tuple[dict[str, Any], bool]:
    content_type = (request.headers.get("content-type") or "").lower()
    accept = (request.headers.get("accept") or "").lower()
    is_msgpack = "msgpack" in content_type
    use_msgpack_resp = is_msgpack or ("msgpack" in accept)
    raw_body = await request.body()
    try:
        body = _unpack_tensor(msgpack.unpackb(raw_body, raw=False)) if is_msgpack else await request.json()
    except (ValueError, TypeError, KeyError, OverflowError, msgpack.UnpackException) as exc:
        raise HTTPException(400, "Invalid policy batch payload") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail="Request body must be a mapping")
    if body.get("mode", "policy_inference") != "policy_inference":
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Unsupported batch_step mode {body.get('mode')!r}; expected 'policy_inference'.",
        )
    return body, use_msgpack_resp


def _validate_policy_tensors(params: OmniDiffusionSamplingParams, batch: int, spec: dict) -> None:
    extra = params.extra_args
    data = extra.get("preprocessed_inputs")
    if data is None and "noise" not in extra:
        return

    def tensor(name: str, value: Any, *shapes: tuple[int, ...]) -> np.ndarray:
        array = np.asarray(value)
        if array.shape not in shapes or array.dtype.kind not in "biuf":
            raise ValueError(f"{name} must be numeric with shape {shapes}")
        if not np.isfinite(array.astype(np.float32, copy=False)).all():
            raise ValueError(f"{name} must contain finite values")
        return array

    if data is None:
        tensor("noise", extra["noise"], (batch, *spec["action_shape"]))
        return

    tokens = np.asarray(data["lang_tokens"])
    if (
        not tokens.shape[1]
        or tokens.dtype.kind not in "iu"
        or (tokens < 0).any()
        or (tokens >= spec["vocab_size"]).any()
    ):
        raise ValueError("lang_tokens must contain integer token IDs within the model vocabulary")
    tensor("lang_masks", data.get("lang_masks"), tokens.shape)
    images, masks = data.get("images"), data.get("image_masks")
    if (
        not isinstance(images, (list, np.ndarray))
        or not isinstance(masks, (list, np.ndarray))
        or not len(images)
        or len(images) != len(masks)
    ):
        raise ValueError("images and image_masks must have the same nonzero number of views")
    if len(images) != spec["max_cameras"]:
        raise ValueError(f"images and image_masks must contain {spec['max_cameras']} camera slots")
    for image, mask in zip(images, masks, strict=True):
        tensor("images", image, (batch, 3, *spec["image_resolution"]))
        tensor("image_masks", mask, (batch,))

    steps = params.num_inference_steps or spec["num_inference_steps"]
    shape = (batch, *spec["action_shape"])
    if data.get("noise") is not None:
        tensor("noise", data["noise"], shape)
    if data.get("step_noises") is not None:
        tensor("step_noises", data["step_noises"], (steps, *shape))
    if data.get("sigmas") is not None:
        sigmas = tensor("sigmas", data["sigmas"], (steps,), (batch, steps))
        if (sigmas < 0).any():
            raise ValueError("sigmas must be nonnegative")


def _build_sampling_params(
    body: dict[str, Any], *, raw_batch: bool = False
) -> tuple[OmniDiffusionSamplingParams, list[str]]:
    extra_args: dict[str, Any] = {"return_trajectory_latents": bool(body.get("return_trajectory_latents", False))}
    if body.get("preprocessed_inputs") is not None:
        extra_args["preprocessed_inputs"] = body["preprocessed_inputs"]
        lang_tokens = np.asarray(body["preprocessed_inputs"].get("lang_tokens"))
        if lang_tokens.ndim != 2 or not lang_tokens.shape[0]:
            raise HTTPException(400, "lang_tokens must have shape [batch, length] with a nonempty batch")
        bsz = lang_tokens.shape[0]
        raw_ids = body.get("item_ids")
        if raw_ids is not None and (not isinstance(raw_ids, list) or len(raw_ids) != bsz):
            raise HTTPException(400, "item_ids must contain one ID per input row")
        item_ids = [str(x) for x in raw_ids] if raw_ids is not None else [f"item-{i}" for i in range(bsz)]
    elif isinstance(body.get("items"), list) and body["items"]:
        items = body["items"]
        if any(not isinstance(it, dict) or not isinstance(it.get("robot_obs"), dict) for it in items):
            raise HTTPException(400, "Each raw item must include a robot_obs mapping")
        item_ids = [str(it.get("item_id", f"item-{i}")) for i, it in enumerate(items)]
        observations = [it["robot_obs"] for it in items]
        extra_args["robot_obs"] = observations if raw_batch else observations[0]
        if any("noise" in it for it in items):
            if not all("noise" in it for it in items):
                raise HTTPException(400, "Supply noise for every raw item or for none")
            extra_args["noise"] = np.stack([np.asarray(it["noise"], dtype=np.float32) for it in items], axis=0)
    else:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="batch_step requires either 'preprocessed_inputs' or non-empty 'items'.",
        )

    sp_kwargs: dict[str, Any] = {"extra_args": extra_args}
    if body.get("num_inference_steps") is not None:
        sp_kwargs["num_inference_steps"] = body["num_inference_steps"]
    if body.get("seed") is not None:
        sp_kwargs["seed"] = int(body["seed"])
    params = OmniDiffusionSamplingParams(**sp_kwargs)
    resolve_num_inference_steps(params)
    return params, item_ids


def _format_batch_response(
    *,
    request_id: str,
    step_id: Any,
    actual_version: str,
    item_ids: list[str],
    result: Any,
    batched_response: bool,
) -> dict[str, Any]:
    custom_out = getattr(result, "multimodal_output", None) or getattr(result, "custom_output", None)
    if custom_out is None:
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            detail=f"Unexpected output structure from engine: {type(result)}",
        )
    actions = custom_out.get("actions")
    if actions is None:
        raise HTTPException(500, "Policy pipeline returned no actions")
    model_actions = custom_out.get("model_actions")
    chains = custom_out.get("chains")
    if chains is None:
        chains = getattr(result, "trajectory_latents", None)
    transition_logprobs = custom_out.get("transition_logprobs")
    if transition_logprobs is None:
        transition_logprobs = getattr(result, "trajectory_log_probs", None)

    base: dict[str, Any] = {
        "request_id": request_id,
        "committed_step_id": step_id,
        "actual_policy_version": actual_version,
        "status": "ok",
    }
    if batched_response:
        base.update({"item_ids": item_ids, "actions": actions})
        if model_actions is not None:
            base["model_actions"] = model_actions
        if chains is not None:
            base["chains"] = chains
        if transition_logprobs is not None:
            base["transition_logprobs"] = transition_logprobs
        return base

    bsz = len(item_ids)

    def slice_item(arr, i):
        return arr[i] if bsz > 1 or getattr(arr, "ndim", None) == 3 else arr

    resp_items = []
    for i, item_id in enumerate(item_ids):
        entry: dict[str, Any] = {
            "item_id": item_id,
            "status": "ok",
            "actual_policy_version": actual_version,
            "actions": slice_item(actions, i),
        }
        if model_actions is not None:
            entry["model_actions"] = slice_item(model_actions, i)
        if chains is not None:
            entry["chains"] = chains[i]
        if transition_logprobs is not None:
            entry["transition_logprobs"] = transition_logprobs[i]
        resp_items.append(entry)
    base["items"] = resp_items
    return base


@router.post("/v1/realtime/batch_step")
async def realtime_batch_step(request: Request):
    body, use_msgpack_resp = await _decode_batch_body(request)
    engine = _get_engine_client(request)
    preprocessed = body.get("preprocessed_inputs")
    if preprocessed is not None and not isinstance(preprocessed, dict):
        raise HTTPException(400, "preprocessed_inputs must be a mapping")
    items = body.get("items")
    if preprocessed is not None and items is not None:
        raise HTTPException(400, "Provide either items or preprocessed_inputs")
    has_noise = isinstance(items, list) and any(isinstance(item, dict) and "noise" in item for item in items)
    pipeline, spec = await _policy_pipeline(engine, tensor_inputs=preprocessed is not None or has_noise)
    inputs = getattr(pipeline, "policy_rollout_inputs", ())
    kind = "preprocessed" if preprocessed is not None else "raw"
    if kind not in inputs:
        raise HTTPException(422, f"This pipeline does not support {kind} policy inputs")
    if has_noise and "noise" not in inputs:
        raise HTTPException(422, "This pipeline does not support explicit noise")
    for option in ("num_inference_steps", "seed"):
        if body.get(option) is not None and option not in inputs:
            raise HTTPException(422, f"This pipeline does not support overriding {option}")
    if body.get("return_trajectory_latents") and (kind != "preprocessed" or "trace" not in inputs):
        raise HTTPException(422, "Training trace requires a trace-capable pipeline and preprocessed inputs")
    if kind == "raw" and isinstance(body.get("items"), list) and len(body["items"]) > 1 and "raw_batch" not in inputs:
        raise HTTPException(422, "This pipeline supports only a single raw observation")
    expected_version = body.get("expected_policy_version")
    binding = PolicyVersionBinding(None if expected_version is None else str(expected_version))

    request_id = str(body.get("request_id") or f"batch-step-{uuid.uuid4().hex}")
    try:
        sampling_params, item_ids = _build_sampling_params(body, raw_batch="raw_batch" in inputs)
        _validate_policy_tensors(sampling_params, len(item_ids), spec)
    except (ValueError, TypeError, OverflowError) as err:
        raise HTTPException(400, str(err)) from err
    num_stages = len(getattr(engine, "stage_list", [None])) or 1

    result = None
    try:
        async for output in engine.generate(
            prompt={"prompt": ""},
            request_id=request_id,
            sampling_params_list=[sampling_params] * num_stages,
            policy_version=binding,
        ):
            result = output
    except WeightUpdateUnavailableError as err:
        raise HTTPException(503, "Policy weights are unavailable") from err
    except WeightUpdateConflictError:
        return _encode_response(
            {
                "error": "POLICY_VERSION_MISMATCH",
                "expected_policy_version": binding.expected,
                "actual_policy_version": binding.actual,
            },
            use_msgpack=use_msgpack_resp,
            status_code=HTTPStatus.CONFLICT,
        )
    if result is None or binding.actual is None:
        raise HTTPException(500, "Engine returned no version-bound policy output")

    payload = _format_batch_response(
        request_id=request_id,
        step_id=body.get("step_id"),
        actual_version=binding.actual,
        item_ids=item_ids,
        result=result,
        batched_response=bool(body.get("batched_response", False)),
    )
    return _encode_response(payload, use_msgpack=use_msgpack_resp)
