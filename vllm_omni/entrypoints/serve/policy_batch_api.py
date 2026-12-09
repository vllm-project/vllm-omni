# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Batch HTTP policy rollout API for vLLM-Omni (RLinf / VLA integration).

Implements ``POST /v1/realtime/batch_step`` (``mode="policy_inference"``) and
``GET /v1/rl/capabilities`` following the converged design in vLLM-Omni #11279
and RLinf #1960:
- Supports both ``application/msgpack`` (compact tensor transport) and JSON.
- Supports both raw OpenPI ``robot_obs`` items (eval) and RLinf-preprocessed
  tensor batches with per-step ``sigmas`` / ``noise`` (train).
- Enforces ``expected_policy_version`` checks and echoes the actual executed
  ``actual_policy_version`` and ``committed_step_id``.
"""

from __future__ import annotations

import uuid
from http import HTTPStatus
from typing import Any

import msgpack
import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from vllm.logger import init_logger

from vllm_omni.inputs.data import OmniDiffusionSamplingParams

logger = init_logger(__name__)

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
            arr = np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"])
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


def _get_weight_version(engine: Any) -> str:
    getter = getattr(engine, "get_weight_version", None)
    if callable(getter):
        return str(getter())
    return str(getattr(engine, "_weight_version", "0"))


@router.get("/v1/rl/capabilities")
async def get_rl_capabilities(request: Request):
    engine = _get_engine_client(request)
    return JSONResponse(
        content={
            "schema_version": "rlinf-rollout/v1",
            "endpoints": ["/v1/realtime/batch_step"],
            "modes": ["policy_inference"],
            "eval": True,
            "train_trace": True,
            "weight_reload": bool(getattr(engine, "weight_transfer_enabled", False)),
            "weight_version": _get_weight_version(engine),
            "response_transports": ["msgpack", "json"],
        }
    )


@router.post("/v1/realtime/batch_step")
async def realtime_batch_step(request: Request):
    content_type = (request.headers.get("content-type") or "").lower()
    accept = (request.headers.get("accept") or "").lower()
    is_msgpack_req = "msgpack" in content_type
    use_msgpack_resp = is_msgpack_req or ("msgpack" in accept)

    raw_body = await request.body()
    try:
        if is_msgpack_req:
            body = _unpack_tensor(msgpack.unpackb(raw_body, raw=False))
        else:
            body = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail=f"Failed to decode request body: {exc}",
        ) from exc

    if not isinstance(body, dict):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a mapping",
        )

    mode = body.get("mode", "policy_inference")
    if mode != "policy_inference":
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Unsupported batch_step mode {mode!r}; expected 'policy_inference'.",
        )

    engine = _get_engine_client(request)
    actual_version = _get_weight_version(engine)
    expected_version = body.get("expected_policy_version")
    if expected_version is not None and str(expected_version) != actual_version:
        return _encode_response(
            {
                "error": "POLICY_VERSION_MISMATCH",
                "expected_policy_version": str(expected_version),
                "actual_policy_version": actual_version,
            },
            use_msgpack=use_msgpack_resp,
            status_code=HTTPStatus.CONFLICT,
        )

    request_id = str(body.get("request_id") or f"batch-step-{uuid.uuid4().hex}")
    step_id = body.get("step_id")
    num_steps = body.get("num_inference_steps")
    return_trace = bool(body.get("return_trajectory_latents", False))
    batched_response = bool(body.get("batched_response", False))

    extra_args: dict[str, Any] = {"return_trajectory_latents": return_trace}
    item_ids: list[str] = []

    if "preprocessed_inputs" in body and body["preprocessed_inputs"] is not None:
        extra_args["preprocessed_inputs"] = body["preprocessed_inputs"]
        raw_ids = body.get("item_ids")
        if raw_ids is not None:
            item_ids = [str(x) for x in raw_ids]
        else:
            lang_tokens = body["preprocessed_inputs"]["lang_tokens"]
            bsz = int(np.asarray(lang_tokens).shape[0])
            item_ids = [f"item-{i}" for i in range(bsz)]
    elif "items" in body and isinstance(body["items"], list) and len(body["items"]) > 0:
        items = body["items"]
        item_ids = [str(it.get("item_id", f"item-{i}")) for i, it in enumerate(items)]
        extra_args["robot_obs"] = [it["robot_obs"] for it in items]
        if any("noise" in it for it in items):
            extra_args["noise"] = np.stack([np.asarray(it["noise"], dtype=np.float32) for it in items], axis=0)
    else:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="batch_step requires either 'preprocessed_inputs' or non-empty 'items'.",
        )

    sp_kwargs: dict[str, Any] = {"extra_args": extra_args}
    if num_steps is not None:
        sp_kwargs["num_inference_steps"] = int(num_steps)
    if body.get("seed") is not None:
        sp_kwargs["seed"] = int(body["seed"])
    sampling_params = OmniDiffusionSamplingParams(**sp_kwargs)

    # Determine number of stages to build sampling_params_list
    num_stages = len(getattr(engine, "stage_list", [None])) or 1
    sampling_params_list = [sampling_params] * num_stages

    result = None
    async for output in engine.generate(
        prompt={"prompt": ""},
        request_id=request_id,
        sampling_params_list=sampling_params_list,
    ):
        result = output

    if result is None:
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            detail="Engine produced no output for batch_step.",
        )

    custom_out = getattr(result, "multimodal_output", None) or getattr(result, "custom_output", None)
    if custom_out is None:
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            detail=f"Unexpected output structure from engine: {type(result)}",
        )

    actions = custom_out.get("actions")
    model_actions = custom_out.get("model_actions", actions)
    chains = custom_out.get("chains")
    if chains is None:
        chains = getattr(result, "trajectory_latents", None)
    transition_logprobs = custom_out.get("transition_logprobs")
    if transition_logprobs is None:
        transition_logprobs = getattr(result, "trajectory_log_probs", None)

    if batched_response:
        payload: dict[str, Any] = {
            "request_id": request_id,
            "committed_step_id": step_id,
            "actual_policy_version": actual_version,
            "status": "ok",
            "item_ids": item_ids,
            "actions": actions,
            "model_actions": model_actions,
        }
        if chains is not None:
            payload["chains"] = chains
        if transition_logprobs is not None:
            payload["transition_logprobs"] = transition_logprobs
        return _encode_response(payload, use_msgpack=use_msgpack_resp)

    resp_items: list[dict[str, Any]] = []
    bsz = len(item_ids)
    for i in range(bsz):
        item_entry: dict[str, Any] = {
            "item_id": item_ids[i],
            "status": "ok",
            "actual_policy_version": actual_version,
            "actions": actions[i] if bsz > 1 or (hasattr(actions, "ndim") and actions.ndim == 3) else actions,
        }
        if model_actions is not None:
            item_entry["model_actions"] = (
                model_actions[i]
                if bsz > 1 or (hasattr(model_actions, "ndim") and model_actions.ndim == 3)
                else model_actions
            )
        if chains is not None:
            item_entry["chains"] = chains[i]
        if transition_logprobs is not None:
            item_entry["transition_logprobs"] = transition_logprobs[i]
        resp_items.append(item_entry)

    return _encode_response(
        {
            "request_id": request_id,
            "committed_step_id": step_id,
            "actual_policy_version": actual_version,
            "status": "ok",
            "items": resp_items,
        },
        use_msgpack=use_msgpack_resp,
    )
