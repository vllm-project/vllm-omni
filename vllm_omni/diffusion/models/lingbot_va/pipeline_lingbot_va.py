# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""LingBot-VA policy pipeline behind the OpenPI robot inference API.

One worker owns one native LingBot-VA model instance and at most one active
session. OpenPI requests carry ``robot_obs``, ``session_id`` and ``reset`` in
``sampling_params.extra_args``. The first request of a session resets native
caches and returns action chunk 0. Each later request carries ``key_frames``
and the previous ``state`` chunk, updates the native KV cache, then returns
the next chunk. Actions leave as execution-ordered float32 ``(16, 7)``. As in
the native LIBERO loop, the client skips the first four rows (frame 0) of the
first chunk and executes all 16 rows of later chunks.

Chunk 0 and chunk 1 are bitwise parity-verified against the same-stack native
reference on the fixed sample. Later chunks reuse this path and are covered by
consistency tests only.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.models.lingbot_va.actions import OPENPI_ACTION_DIM, OPENPI_ACTION_HORIZON
from vllm_omni.diffusion.models.lingbot_va.adapter import LingBotOpenPIAdapter
from vllm_omni.diffusion.models.lingbot_va.backend import LingBotNativeBackend
from vllm_omni.diffusion.models.lingbot_va.protocol import CAMERA_HEIGHT, CAMERA_WIDTH
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

if TYPE_CHECKING:
    from vllm_omni.outputs.output_metadata import DiffusionPayload

ACTION_SPACE = "libero_7d_delta"

# Values advertised to OpenPI clients by this pipeline. A deployment handshake
# must repeat them so clients never shape observations for a different policy.
REQUIRED_POLICY_SERVER_CONFIG: dict[str, Any] = {
    "needs_session_id": True,
    "supports_close_session": True,
    "action_horizon": OPENPI_ACTION_HORIZON,
    "action_dim": OPENPI_ACTION_DIM,
    "action_space": ACTION_SPACE,
    "first_chunk_skip_steps": 4,
    "image_resolution": [CAMERA_HEIGHT, CAMERA_WIDTH],
    "needs_wrist_camera": True,
    "n_external_cameras": 1,
}

VIDEO_OUTPUT_FIELDS = (
    "return_frames",
    "return_trajectory_decoded",
    "return_trajectory_latents",
)
UNSUPPORTED_MODE_FLAGS: dict[str, str] = {
    "return_video": "video output",
    "output_video": "video output",
    "return_logprobs": "log-prob output",
    "return_log_probs": "log-prob output",
    "logprobs": "log-prob output",
    "log_probs": "log-prob output",
    "live_weight_update": "live weight update",
    "weight_update": "live weight update",
    "update_weights": "live weight update",
}


def _is_mode_requested(value: object) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "none", "off"}
    return bool(value)


def _reject_unsupported_modes(params: Any, extra: Mapping[str, Any], robot_obs: object) -> None:
    requested = [
        f"sampling_params.{field} (video output)"
        for field in VIDEO_OUTPUT_FIELDS
        if _is_mode_requested(getattr(params, field, None))
    ]
    for source, mapping in (("extra_args", extra), ("robot_obs", robot_obs)):
        if not isinstance(mapping, Mapping):
            continue
        requested.extend(
            f"{source}.{key} ({capability})"
            for key, capability in UNSUPPORTED_MODE_FLAGS.items()
            if _is_mode_requested(mapping.get(key))
        )
    if requested:
        raise ValueError("LingBot-VA does not support requested mode(s): " + ", ".join(requested))


def _matches_expected(actual: object, expected: object) -> bool:
    if isinstance(expected, bool):
        return type(actual) is bool and actual == expected
    if isinstance(expected, int):
        return type(actual) is int and actual == expected
    if isinstance(expected, list):
        return isinstance(actual, (list, tuple)) and list(actual) == expected
    return actual == expected


class LingBotVAPipeline(nn.Module):
    """Single-worker OpenPI adapter pipeline for LingBot-VA LIBERO."""

    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
        backend: LingBotNativeBackend | None = None,
    ) -> None:
        super().__init__()
        del prefix
        if od_config.parallel_config.world_size != 1:
            raise ValueError("LingBot-VA currently requires one worker (all parallel degrees must be 1).")
        model_config = dict(od_config.model_config or {})
        handshake = model_config.pop("policy_server_config", None)
        if model_config:
            raise ValueError(f"Unknown LingBot-VA model_config keys: {sorted(model_config)}")
        if handshake is not None:
            self._validate_policy_server_config(handshake)
        if backend is None:
            if not od_config.model:
                raise ValueError("LingBot-VA requires --model to point at an existing local checkpoint directory.")
            from vllm_omni.diffusion.models.lingbot_va.checkpoint_backend import LingBotCheckpointBackend
            from vllm_omni.platforms import current_omni_platform

            dtype_name = str(od_config.dtype).removeprefix("torch.")
            if dtype_name not in {"bfloat16", "float16", "float32"}:
                raise ValueError(f"LingBot-VA does not support checkpoint dtype {od_config.dtype}.")
            backend = LingBotCheckpointBackend(
                checkpoint=od_config.model,
                device=current_omni_platform.device_type,
                dtype=dtype_name,
                attention_backend="auto",
            )
        self.backend = backend
        self._adapter = LingBotOpenPIAdapter(backend)

    def load_weights(self, weights=()):
        """Avoid loading a second checkpoint copy through the framework loader.

        The backend owns all checkpoint components and loads them in
        __init__. With no weights_sources the loader passes an empty iterator;
        returning None opts out of its unloaded-weights check.
        """
        for _ in weights:
            pass
        return None

    @staticmethod
    def _validate_policy_server_config(handshake: object) -> None:
        if not isinstance(handshake, Mapping):
            raise ValueError("LingBot-VA policy_server_config must be a mapping.")
        for key, expected in REQUIRED_POLICY_SERVER_CONFIG.items():
            if key not in handshake:
                raise ValueError(f"LingBot-VA policy_server_config.{key} is required and must equal {expected!r}.")
            actual = handshake[key]
            if not _matches_expected(actual, expected):
                raise ValueError(f"LingBot-VA policy_server_config.{key} must equal {expected!r}, got {actual!r}.")

    @torch.no_grad()
    def forward(self, req: DiffusionRequestBatch, **kwargs: Any) -> DiffusionOutput:
        del kwargs
        if req.is_dummy_run():
            dummy = np.zeros((OPENPI_ACTION_HORIZON, OPENPI_ACTION_DIM), dtype=np.float32)
            return DiffusionOutput(output={"actions": dummy})
        if req.num_reqs != 1:
            raise ValueError("LingBot-VA processes one observation at a time; set max_num_seqs=1.")
        params = req.sampling_params
        extra = params.extra_args or {}
        if not isinstance(extra, Mapping):
            raise ValueError("LingBot-VA sampling_params.extra_args must be a mapping.")
        _reject_unsupported_modes(params, extra, extra.get("robot_obs"))
        session_id = extra.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("LingBot-VA requires a non-empty session_id to isolate robot episodes.")
        if extra.get("close_session"):
            self._adapter.close_session(session_id)
            return DiffusionOutput(output={"actions": np.empty((0, OPENPI_ACTION_DIM), dtype=np.float32)})
        robot_obs = extra.get("robot_obs")
        if not isinstance(robot_obs, Mapping):
            raise ValueError("LingBot-VA expects sampling_params.extra_args['robot_obs'] to be a mapping.")
        if extra.get("reset"):
            seed = params.seed
            if seed is not None and type(seed) is not int:
                raise ValueError(f"LingBot-VA sampling_params.seed must be an integer or None, got {seed!r}.")
            result = self._adapter.reset_and_infer(session_id=session_id, robot_obs=robot_obs, seed=seed)
        else:
            result = self._adapter.update_and_infer(session_id=session_id, robot_obs=robot_obs)
        payload: dict[str, Any] = {"actions": result.wire_actions}
        if extra.get("return_diagnostics"):
            diagnostics: DiffusionPayload = {
                "session_id": result.session_id,
                "generation": result.generation,
                "chunk_index": result.chunk_index,
                "context_updated": result.context_updated,
                "native_actions": result.native_actions,
            }
            payload["trajectory"] = diagnostics
        return DiffusionOutput(output=payload)
