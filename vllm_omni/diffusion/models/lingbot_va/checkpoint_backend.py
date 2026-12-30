# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Checkpoint-backed LingBot-VA implementation of the native backend protocol."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from vllm_omni.diffusion.models.lingbot_va.backend import LingBotBackendError
from vllm_omni.diffusion.models.lingbot_va.native_runtime import (
    LingBotLiberoRuntimeConfig,
    LingBotNativeRuntime,
)
from vllm_omni.diffusion.models.lingbot_va.protocol import LingBotContextFeedback, LingBotObservation
from vllm_omni.diffusion.models.lingbot_va.session import LingBotPolicyIdentity

MODEL_REPO = "robbyant/lingbot-va-posttrain-libero-long"
MODEL_REVISION = "0e89d1e753019988aba484e8da2dc0810e264d9f"


def build_policy_identity(
    checkpoint: str | os.PathLike[str],
    *,
    model_name: str = MODEL_REPO,
    model_revision: str = MODEL_REVISION,
    runtime_config: LingBotLiberoRuntimeConfig | None = None,
) -> LingBotPolicyIdentity:
    """Bind a session to checkpoint config, revision and inference constants."""

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if not isinstance(model_revision, str) or not model_revision.strip():
        raise ValueError("model_revision must be a non-empty string")
    root = Path(checkpoint)
    configs = []
    for component in ("transformer", "vae"):
        path = root / component / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"LingBot checkpoint config is missing: {path}")
        configs.append(json.dumps(json.loads(path.read_text()), sort_keys=True, separators=(",", ":")).encode())
    config_hash = hashlib.sha256(b"\0".join(configs)).hexdigest()
    runtime_hash = (runtime_config or LingBotLiberoRuntimeConfig()).sha256()
    # The public identity has three fields. Keep the checkpoint revision in
    # the revision field and bind the in-code normalization/inference constants
    # to it, so sessions cannot cross a backend config change unnoticed.
    revision = f"{model_revision};runtime-{runtime_hash}"
    return LingBotPolicyIdentity(name=model_name, revision=revision, config_sha256=config_hash)


class LingBotCheckpointBackend:
    """One resident LingBot-VA checkpoint behind the OpenPI adapter.

    Construction performs synchronous local checkpoint loading. CPU unit tests
    can inject a small runtime implementing reset, infer_actions, update_context
    and close, while real deployments use LingBotNativeRuntime.
    """

    def __init__(
        self,
        *,
        checkpoint: str | os.PathLike[str],
        device: str = "cpu",
        dtype: str = "bfloat16",
        model_name: str = MODEL_REPO,
        model_revision: str = MODEL_REVISION,
        runtime_config: LingBotLiberoRuntimeConfig | None = None,
        attention_backend: str = "auto",
        runtime: LingBotNativeRuntime | object | None = None,
    ) -> None:
        config = runtime_config or LingBotLiberoRuntimeConfig()
        self._identity = build_policy_identity(
            checkpoint, model_name=model_name, model_revision=model_revision, runtime_config=config
        )
        if runtime is None:
            runtime = LingBotNativeRuntime(
                checkpoint, device=device, dtype=dtype, config=config, attention_backend=attention_backend
            )
            try:
                runtime.load()
            except Exception as exc:
                raise LingBotBackendError(str(exc)) from exc
        self._runtime = runtime

    @property
    def policy_identity(self) -> LingBotPolicyIdentity:
        return self._identity

    def reset(self, *, prompt: str, seed: int | None) -> None:
        try:
            self._runtime.reset(prompt, seed)
        except Exception as exc:
            raise LingBotBackendError(f"LingBot checkpoint reset failed: {exc}") from exc

    def infer_actions(self, observation: LingBotObservation) -> np.ndarray:
        try:
            actions = self._runtime.infer_actions(observation)
        except Exception as exc:
            raise LingBotBackendError(f"LingBot checkpoint action inference failed: {exc}") from exc
        if not isinstance(actions, np.ndarray):
            raise LingBotBackendError(f"LingBot checkpoint returned {type(actions).__name__}, expected NumPy actions")
        return actions

    def update_context(self, feedback: LingBotContextFeedback) -> None:
        try:
            self._runtime.update_context(feedback)
        except Exception as exc:
            raise LingBotBackendError(f"LingBot checkpoint context update failed: {exc}") from exc

    def close(self) -> None:
        try:
            self._runtime.close()
        except Exception as exc:
            raise LingBotBackendError(f"LingBot checkpoint cache cleanup failed: {exc}") from exc
