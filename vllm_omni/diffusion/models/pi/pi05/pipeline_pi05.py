# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""π0.5 VLA pipeline for vllm-omni.

Entry point for ``DiffusionEngine.step() → pipeline.forward(req)``. Mirrors the
DreamZero contract and the π0 pipeline: the pipeline owns ALL preprocessing. It
reads the raw robot observation from
``req.sampling_params.extra_args["robot_obs"]`` (delivered by the OpenPI
realtime serving layer), builds model inputs, runs flow-matching denoising, and
returns ``DiffusionOutput(output={"actions": ndarray})``.

π0.5 is stateless across calls (no KV reuse, first-order Markov), so
``session_id`` / ``reset`` from the OpenPI protocol are accepted but ignored.

The post-processing order is load-bearing and matches LeRobot::

    unnormalize → absolute actions → to_cpu

``AbsoluteActionsProcessorStep`` must run *after* unnormalization, because a
relative-action checkpoint's ``norm_stats`` are computed in relative space.
"""

from __future__ import annotations

import json
import os
from dataclasses import fields as dataclass_fields
from typing import Any

import numpy as np
import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.models.pi.common import inference_dtype
from vllm_omni.diffusion.models.pi.common import pipeline as pipeline_helpers
from vllm_omni.diffusion.models.pi.pi05.config import SUPPORTED_DTYPE_NAMES, Pi05Config
from vllm_omni.diffusion.models.pi.pi05.modeling_pi05 import Pi05ForActionPrediction
from vllm_omni.diffusion.models.pi.pi05.processor_pi05 import Pi05Processor
from vllm_omni.diffusion.models.pi05_pipeline_config import PI05_PIPELINE as PI05_PIPELINE
from vllm_omni.diffusion.request import OmniDiffusionRequest, PolicyRolloutInputs
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

logger = init_logger(__name__)

# π0.5 pins the PaliGemma tokenizer (LeRobot hardcodes it too).
DEFAULT_PI05_TOKENIZER = "google/paligemma-3b-pt-224"

# float16 is absent deliberately, not by oversight: nothing here has been
# validated against it. The float32/bfloat16 trade-off is in the deploy config
# and recipes/lerobot/Pi05.md.
SUPPORTED_DTYPES = (torch.float32, torch.bfloat16)

# The two lists guard different entry points — what the checkpoint declares
# versus the dtype actually cast to — so they must not drift apart.
assert {str(dtype).split(".")[-1] for dtype in SUPPORTED_DTYPES} == set(SUPPORTED_DTYPE_NAMES)


def _checkpoint_declared_keys(model_dir: str) -> set[str]:
    """The keys the checkpoint's config.json actually carries."""
    path = os.path.join(model_dir, "config.json")
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return set(json.load(f))


def _comparable(value):
    """Compare yaml and checkpoint values without tripping on list/tuple."""
    return list(value) if isinstance(value, (list, tuple)) else value


# The registry imports this public name, and the returned module-level function
# must remain picklable across the orchestrator's multiprocess boundary.
_pi05_post_process = pipeline_helpers.identity_post_process
get_pi05_post_process_func = pipeline_helpers.get_identity_post_process_func


def _require_sigmas(data: dict) -> None:
    if data.get("step_noises") is not None and data.get("sigmas") is None:
        raise ValueError("step_noises require sigmas")


def _validate_policy_inputs(params: OmniDiffusionSamplingParams, spec: dict) -> int:
    num_steps = pipeline_helpers.resolve_num_inference_steps(params)
    extra = params.extra_args
    data = extra.get("preprocessed_inputs")

    def tensor(name: str, value: Any, *shapes: tuple[int, ...]) -> np.ndarray:
        array = np.asarray(value)
        if array.shape not in shapes or array.dtype.kind not in "biuf":
            raise ValueError(f"{name} must be numeric with shape {shapes}")
        if not np.isfinite(array.astype(np.float32, copy=False)).all():
            raise ValueError(f"{name} must contain finite values")
        return array

    if data is None:
        batch = len(extra["robot_obs"])
        if "noise" in extra:
            tensor("noise", extra["noise"], (batch, *spec["action_shape"]))
        return batch

    tokens = np.asarray(data.get("lang_tokens"))
    if tokens.ndim != 2 or not tokens.shape[0]:
        raise ValueError("lang_tokens must have shape [batch, length] with a nonempty batch")
    batch, length = tokens.shape
    if not 0 < length <= spec["tokenizer_max_length"]:
        raise ValueError(f"lang_tokens length must be between 1 and {spec['tokenizer_max_length']}")
    if tokens.dtype.kind not in "iu" or (tokens < 0).any() or (tokens >= spec["vocab_size"]).any():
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

    steps = num_steps or spec["num_inference_steps"]
    shape = (batch, *spec["action_shape"])
    if data.get("noise") is not None:
        tensor("noise", data["noise"], shape)
    _require_sigmas(data)
    if data.get("step_noises") is not None:
        tensor("step_noises", data["step_noises"], (steps, *shape))
    if data.get("sigmas") is not None:
        sigmas = tensor("sigmas", data["sigmas"], (steps,), (batch, steps))
        if (sigmas < 0).any():
            raise ValueError("sigmas must be nonnegative")
        with np.errstate(over="ignore"):
            if not np.isfinite(np.square(sigmas, dtype=np.float32)).all():
                raise ValueError("sigmas must have finite squares in float32")
    return batch


class Pi05Pipeline(nn.Module):
    """π0.5 VLA pipeline: raw robot obs → continuous action chunk.

    Registered as ``"Pi05Pipeline"`` in the diffusion registry.
    """

    policy_rollout_inputs = PolicyRolloutInputs(
        raw=True,
        raw_batch=True,
        preprocessed=True,
        trace=True,
        noise=True,
        num_inference_steps=True,
        seed=True,
        validate=_validate_policy_inputs,
    )
    supports_weight_reload = True
    supports_inplace_weight_reload = True

    def policy_rollout_spec(self) -> dict:
        return {
            "tokenizer_max_length": self.config.tokenizer_max_length,
            "vocab_size": self.model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.num_embeddings,
            "action_shape": (self.model.action_horizon, self.model.action_dim),
            "image_resolution": self.config.image_resolution,
            "max_cameras": self.config.max_cameras,
            "num_inference_steps": self.model.num_inference_steps,
        }

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.prefix = prefix
        self.model_dir = pipeline_helpers.resolve_model_dir(od_config.model)
        self.config = self._build_config(od_config)

        custom_args = od_config.custom_pipeline_args or {}
        default_tokenizer = pipeline_helpers.resolve_tokenizer_source(self.model_dir, DEFAULT_PI05_TOKENIZER)
        self.tokenizer_source = str(custom_args.get("tokenizer", default_tokenizer))

        self._torch_dtype = self._resolve_dtype(od_config)
        if self.config.rlinf_replay_enabled and (not self._openpi_checkpoint or self._torch_dtype != torch.bfloat16):
            raise ValueError("RLinf replay requires a config-less OpenPI checkpoint and bfloat16 serving.")
        self._device = pipeline_helpers.resolve_device()

        self.tokenizer = self._load_tokenizer()
        self.model = self._initialize_model()

        self.processor = Pi05Processor(self.config, self.tokenizer, self._device)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _build_config(self, od_config: OmniDiffusionConfig) -> Pi05Config:
        """Read the config from the checkpoint, then let the deploy yaml override it."""
        has_cfg = self.model_dir and os.path.isfile(os.path.join(self.model_dir, "config.json"))
        self._openpi_checkpoint = not has_cfg
        checkpoint_config = Pi05Config.from_pretrained(self.model_dir) if has_cfg else None
        if checkpoint_config is None:
            if not od_config.model_config:
                raise ValueError("A checkpoint without config.json requires an explicit Pi05 deployment model_config")
            return Pi05Config.from_model_config(od_config.model_config)
        if not od_config.model_config:
            return checkpoint_config

        resolved = {
            item.name: getattr(checkpoint_config, item.name) for item in dataclass_fields(Pi05Config) if item.init
        }
        # Only a key the checkpoint actually declares can disagree with the yaml.
        # Comparing against the dataclass default instead would report every
        # serving-only field, such as policy_server_config, on every start.
        declared_keys = _checkpoint_declared_keys(self.model_dir)
        for key, value in od_config.model_config.items():
            if key in resolved and key in declared_keys and _comparable(value) != _comparable(resolved[key]):
                logger.warning(
                    "Pi05Pipeline: the deploy config sets %s=%r, overriding %r from the checkpoint.",
                    key,
                    value,
                    resolved[key],
                )
        resolved.update(od_config.model_config)
        return Pi05Config.from_model_config(resolved)

    @staticmethod
    def _resolve_dtype(od_config: OmniDiffusionConfig) -> torch.dtype:
        """Resolve the dtype the weights are actually cast to.

        This is the load-bearing check, not ``Pi05Config.dtype``: the cast in
        :meth:`_initialize_model` reads the *top-level* ``OmniDiffusionConfig``
        field, so a guard on the model config alone would let an unsupported
        dtype through. See :data:`SUPPORTED_DTYPES` for why float16 is excluded.
        """
        dt = od_config.dtype
        resolved = dt if isinstance(dt, torch.dtype) else getattr(torch, str(dt).split(".")[-1], None)
        if resolved not in SUPPORTED_DTYPES:
            raise ValueError(
                f"Unsupported π0.5 dtype: {dt!r}. Supported: "
                f"{', '.join(sorted(str(d).split('.')[-1] for d in SUPPORTED_DTYPES))}."
            )
        return resolved

    def _load_tokenizer(self):
        from transformers import AutoTokenizer

        # padding_side="right" is part of the π0.5 spec: the prefix is a fixed
        # 200-token block whose live tokens must start at index 0.
        return AutoTokenizer.from_pretrained(self.tokenizer_source, padding_side="right")

    def _initialize_model(self) -> Pi05ForActionPrediction:
        if not pipeline_helpers.has_safetensors_checkpoint(self.model_dir):
            expected = os.path.join(self.model_dir or "<missing-model-dir>", "model.safetensors")
            raise FileNotFoundError(f"π0.5 serving requires checkpoint weights at {expected}.")
        model = Pi05ForActionPrediction(self.config)
        inference_dtype.apply_pi_inference_dtype(model, self._torch_dtype)
        model.to(device=self._device)
        self._load_checkpoint(model)
        model.eval()
        return model

    def _load_checkpoint(self, model: Pi05ForActionPrediction) -> None:
        import safetensors.torch

        path = os.path.join(self.model_dir, "model.safetensors")
        logger.info("Pi05Pipeline: loading π0.5 weights from %s", path)
        try:
            if self._openpi_checkpoint and self._torch_dtype == torch.bfloat16:
                model.enable_openpi_bf16()
            state = safetensors.torch.load_file(path)
            self._checkpoint_keys = model.load_weights(state.items())
        except Exception as exc:
            raise RuntimeError(f"Failed to load complete π0.5 checkpoint {path}: {exc}") from exc

    # ------------------------------------------------------------------
    # Framework weight-loading hook
    # ------------------------------------------------------------------
    def load_weights(self, weights=()):  # noqa: D401
        """Apply streamed WTE weights into the π0.5 model (non-strict per chunk)."""
        weight_list = list(weights)
        if not weight_list:
            return None
        filled = self.model.load_weights(weight_list, strict=False, allowed_keys=self._checkpoint_keys, from_actor=True)
        return {f"model.{k}" for k in filled}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def forward(self, req: OmniDiffusionRequest, **kwargs) -> DiffusionOutput:
        num_steps = pipeline_helpers.resolve_num_inference_steps(req.sampling_params)
        extra_args = getattr(req.sampling_params, "extra_args", None) or {}
        preprocessed = extra_args.get("preprocessed_inputs")
        robot_obs = extra_args.get("robot_obs")
        return_trace = bool(extra_args.get("return_trajectory_latents", False))

        if preprocessed is not None:
            _require_sigmas(preprocessed)
            images = [torch.as_tensor(img, device=self._device, dtype=torch.float32) for img in preprocessed["images"]]
            image_masks = [
                torch.as_tensor(mask, device=self._device, dtype=torch.bool) for mask in preprocessed["image_masks"]
            ]
            lang_tokens = torch.as_tensor(preprocessed["lang_tokens"], device=self._device, dtype=torch.long)
            lang_masks = torch.as_tensor(preprocessed["lang_masks"], device=self._device, dtype=torch.bool)
            sigmas = preprocessed.get("sigmas")
            sigmas_t = torch.as_tensor(sigmas, device=self._device, dtype=torch.float32) if sigmas is not None else None
            noise = preprocessed.get("noise")
            noise_t = torch.as_tensor(noise, device=self._device, dtype=torch.float32) if noise is not None else None
            step_noises = preprocessed.get("step_noises")
            step_noises_t = (
                torch.as_tensor(step_noises, device=self._device, dtype=torch.float32)
                if step_noises is not None
                else None
            )
            if return_trace or sigmas_t is not None:
                actions, chains, transition_logprobs = self.model.sample_actions_with_trace(
                    images=images,
                    image_masks=image_masks,
                    lang_tokens=lang_tokens,
                    lang_masks=lang_masks,
                    noise=noise_t,
                    num_steps=num_steps,
                    sigmas=sigmas_t,
                    step_noises=step_noises_t,
                    return_trace=return_trace,
                    generator=req.sampling_params.generator,
                )
                actions_np = actions.float().cpu().numpy()
                return DiffusionOutput(
                    output={"actions": actions_np, "model_actions": actions_np},
                    trajectory_latents=chains.cpu() if chains is not None else None,
                    trajectory_log_probs=transition_logprobs.cpu() if transition_logprobs is not None else None,
                )
            actions = self.model.sample_actions(
                images=images,
                image_masks=image_masks,
                lang_tokens=lang_tokens,
                lang_masks=lang_masks,
                noise=noise_t,
                num_steps=num_steps,
                generator=req.sampling_params.generator,
            )
            actions_np = actions.float().cpu().numpy()
            return DiffusionOutput(output={"actions": actions_np, "model_actions": actions_np})

        if robot_obs is None:
            # Dummy warmup path (no obs): return zeros so engine warmup/capture
            # doesn't crash. Mirrors DreamZero's dummy-run handling.
            first_prompt = req.prompts[0] if req.prompts else ""
            prompt = first_prompt if isinstance(first_prompt, str) else (first_prompt.get("prompt") or "")
            if prompt == "dummy run" or num_steps == 1:
                logger.info("Pi05Pipeline: dummy warmup request without robot_obs — returning zeros.")
                return DiffusionOutput(
                    output={
                        "actions": np.zeros(
                            (self.config.chunk_size, self.config.action_dim),
                            dtype=np.float32,
                        )
                    },
                )
            return DiffusionOutput(
                error="Pi05Pipeline requires robot_obs or preprocessed_inputs in sampling_params.extra_args.",
            )

        is_batched = isinstance(robot_obs, list)
        obs_list = robot_obs if is_batched else [robot_obs]
        per_item = [self.processor.build_model_inputs(obs) for obs in obs_list]
        num_views = len(per_item[0][0])
        images = [torch.cat([it[0][v] for it in per_item], dim=0) for v in range(num_views)]
        image_masks = [torch.cat([it[1][v] for it in per_item], dim=0) for v in range(num_views)]
        lang_tokens = torch.cat([it[2] for it in per_item], dim=0)
        lang_masks = torch.cat([it[3] for it in per_item], dim=0)
        noise = extra_args.get("noise")
        noise_t = torch.as_tensor(noise, device=self._device, dtype=torch.float32) if noise is not None else None
        actions = self.model.sample_actions(
            images=images,
            image_masks=image_masks,
            lang_tokens=lang_tokens,
            lang_masks=lang_masks,
            num_steps=num_steps,
            generator=req.sampling_params.generator,
            **({"noise": noise_t} if noise_t is not None else {}),
        )
        decoded = [self.processor.build_model_outputs(actions[i : i + 1], obs_list[i]) for i in range(len(obs_list))]
        return DiffusionOutput(
            output={
                "actions": np.stack(decoded, axis=0) if is_batched else decoded[0],
                "model_actions": actions.float().cpu().numpy(),
            }
        )
