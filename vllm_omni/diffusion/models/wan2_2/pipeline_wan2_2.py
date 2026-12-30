# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterable
from typing import Any, ClassVar

import PIL.Image
import torch
from diffusers.utils.torch_utils import randn_tensor
from torch import nn
from transformers import AutoTokenizer, UMT5EncoderModel
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.sequence import IntermediateTensors

from vllm_omni.config.stage_config import DiffusionStageRole, resolve_diffusion_stage_role
from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin
from vllm_omni.diffusion.distributed.pipeline_parallel import AsyncLatents, PipelineParallelMixin
from vllm_omni.diffusion.distributed.utils import empty_cache_between_requests, get_local_device
from vllm_omni.diffusion.forward_context import (
    DenoiseProgressMixin,
    begin_scheduled_denoise,
    check_scheduler_sigmas,
    clear_scheduled_denoise_step_on_exit,
    get_forward_context,
    is_forward_context_available,
)
from vllm_omni.diffusion.graph import build_denoise_graph_runner, release_denoise_graphs_after_denoise
from vllm_omni.diffusion.lora.loader import WanLoraLoaderMixin
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoValueRange,
)
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch, prefetch_subfolders
from vllm_omni.diffusion.models.dmd2 import DMD2PipelineMixin
from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery, role_loads_component
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin, _is_rank_zero
from vllm_omni.diffusion.models.schedulers import FlowUniPCMultistepScheduler
from vllm_omni.diffusion.models.wan2_2.chunked_mp4 import (
    resolve_wan_output_fps,
    resolve_wan_preencode_batch_frames,
    resolve_wan_preencode_mp4,
    resolve_wan_video_codec_options,
    wan_preencoded_mp4_payload,
)
from vllm_omni.diffusion.models.wan2_2.conditioning import (
    conditioning_metadata,
    effective_wan_dimensions,
    encode_wan_image_condition,
    prepare_wan_image_tensor,
    validate_wan_batch_settings,
    validate_wan_conditioning,
    wan_first_frame_mask,
)
from vllm_omni.diffusion.models.wan2_2.scheduling_wan_euler import WanEulerScheduler
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanSelfAttention, WanTransformer3DModel
from vllm_omni.diffusion.offloader import OffloadPlan
from vllm_omni.diffusion.postprocess import interpolate_video_tensor
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.chunked_video import decode_to_mp4
from vllm_omni.diffusion.utils.flow_matching import normalize_shift
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch, split_diffusion_output_by_request
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt
from vllm_omni.platforms import current_omni_platform

logger = logging.getLogger(__name__)
DEBUG_PERF = False
WAN_SAMPLE_SOLVER_CHOICES = {"unipc", "euler"}
FASTWAN_DMD_TIMESTEPS = (1000.0, 757.0, 522.0)
FASTWAN_DMD_SCHEDULER_SHIFT = 8.0


def load_wan_vae_scale_factors(model: str, local_files_only: bool) -> tuple[int, int]:
    vae_config = DistributedAutoencoderKLWan.load_config(
        model,
        subfolder="vae",
        local_files_only=local_files_only,
    )
    return vae_config.get("scale_factor_temporal", 4), vae_config.get("scale_factor_spatial", 8)


def build_wan_scheduler(sample_solver: str, flow_shift: float) -> Any:
    if sample_solver == "unipc":
        # Keep native Wan's unshifted training endpoints; set_timesteps applies
        # the requested shift to the interpolated inference sigmas.
        return FlowUniPCMultistepScheduler(
            num_train_timesteps=1000,
            shift=1.0,
            prediction_type="flow_prediction",
        )
    if sample_solver == "euler":
        return WanEulerScheduler(
            num_train_timesteps=1000,
            shift=flow_shift,
        )

    raise ValueError(
        f"Unsupported Wan sample_solver: {sample_solver}. Expected one of: {sorted(WAN_SAMPLE_SOLVER_CHOICES)}"
    )


def refresh_cache_for_denoise_schedule(pipeline: Any, timesteps: torch.Tensor, boundary_timestep: float | None) -> None:
    """Size an active Cache-DiT context to the schedule forward() resolved for this request.

    The model runner refreshes cache state before forward() starts, when the
    request's sample solver, flow shift and boundary are not resolved yet. Call
    this once they are, so each expert's step budget is counted from the exact
    timesteps diffuse() will route to it.
    """
    refresh = getattr(pipeline, "_cache_dit_refresh_for_schedule", None)
    if refresh is not None:
        refresh(pipeline, timesteps, boundary_timestep)


def set_wan_cache_cfg(pipeline: nn.Module, do_cfg: bool, do_cfg_2: bool | None = None) -> None:
    """Match each resident expert's Cache-DiT context to its upcoming denoise loop."""
    if getattr(pipeline, "_cache_dit_refresh_for_schedule", None) is None:
        return

    from vllm_omni.diffusion.cache.cachedit import set_separate_cfg

    if pipeline.transformer is not None:
        set_separate_cfg(pipeline.transformer, do_cfg)
    transformer_2 = getattr(pipeline, "transformer_2", None)
    if transformer_2 is not None:
        set_separate_cfg(transformer_2, do_cfg if do_cfg_2 is None else do_cfg_2)


def load_wan_weights_with_optional_gate(model: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
    """Load Wan weights and discard optional VSA gates absent from the checkpoint."""
    gate_param_names = {name for name, _ in model.named_parameters() if ".to_gate_compress." in name}
    has_gate_compress_weights = False

    def tracked_weights():
        nonlocal has_gate_compress_weights
        for name, weight in weights:
            if ".to_gate_compress." in name:
                has_gate_compress_weights = True
            yield name, weight

    loaded_weights = AutoWeightsLoader(model).load_weights(tracked_weights())
    setattr(model, "has_gate_compress_weights", has_gate_compress_weights)
    if not has_gate_compress_weights:
        for module in model.modules():
            if isinstance(module, WanSelfAttention):
                module.to_gate_compress = None

    # Optional gate parameters are absent from public FullAttn/DMD checkpoints.
    loaded_weights.update(gate_param_names)
    return loaded_weights


def resolve_wan_sample_solver(req: OmniDiffusionRequest, default: str = "unipc") -> str:
    extra_args = getattr(req.sampling_params, "extra_args", {}) or {}
    raw = extra_args.get("sample_solver", default)
    sample_solver = str(raw).strip().lower()
    if sample_solver not in WAN_SAMPLE_SOLVER_CHOICES:
        raise OmniClientError(f"Invalid sample_solver={raw!r}. Expected one of: {sorted(WAN_SAMPLE_SOLVER_CHOICES)}")
    return sample_solver


def resolve_wan_flow_shift(req: OmniDiffusionRequest, od_config: OmniDiffusionConfig) -> float:
    extra_args = getattr(req.sampling_params, "extra_args", {}) or {}
    raw_flow_shift = extra_args.get("flow_shift")
    if raw_flow_shift is None:
        raw_flow_shift = od_config.flow_shift if od_config.flow_shift is not None else 5.0

    try:
        return normalize_shift(raw_flow_shift, name="flow_shift")
    except ValueError as exc:
        raise OmniClientError(str(exc)) from exc


def resolve_wan_boundary_ratio(
    engine_boundary_ratio: float | None,
    sampling_params: OmniDiffusionSamplingParams,
    warn_context: str | None = None,
) -> float:
    """Return the effective MoE boundary: engine override, then request, then 0.875."""
    if engine_boundary_ratio is not None:
        return engine_boundary_ratio
    if sampling_params.boundary_ratio is not None:
        return sampling_params.boundary_ratio
    if warn_context is not None:
        logger.warning("boundary_ratio is required for %s generation. using default value 0.875", warn_context)
    return 0.875


def resolve_wan_guidance_scales(
    sampling_params: OmniDiffusionSamplingParams,
    default_guidance_scale: float,
) -> tuple[float, float]:
    guidance_scale = (
        sampling_params.guidance_scale if sampling_params.guidance_scale_provided else default_guidance_scale
    )
    guidance_low = guidance_scale if isinstance(guidance_scale, (int, float)) else guidance_scale[0]
    guidance_high = (
        sampling_params.guidance_scale_2
        if sampling_params.guidance_scale_2_provided and sampling_params.guidance_scale_2 is not None
        else (
            guidance_scale[1] if isinstance(guidance_scale, (list, tuple)) and len(guidance_scale) > 1 else guidance_low
        )
    )
    return guidance_low, guidance_high


def retrieve_latents(
    encoder_output: torch.Tensor,
    generator: torch.Generator | None = None,
    sample_mode: str = "sample",
):
    """Retrieve latents from VAE encoder output."""
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, "latents"):
        return encoder_output.latents
    else:
        raise AttributeError("Could not access latents of provided encoder_output")


def load_transformer_config(model_path: str, subfolder: str = "transformer", local_files_only: bool = True) -> dict:
    """Load transformer config from model directory or HF Hub."""
    if local_files_only:
        config_path = os.path.join(model_path, subfolder, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                return json.load(f)
    else:
        # Try to download config from HF Hub
        try:
            from vllm_omni.transformers_utils.repo_utils import hf_api

            config_path = hf_api().hf_hub_download(
                repo_id=model_path,
                filename=f"{subfolder}/config.json",
            )
            with open(config_path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def resolve_wan_transformer_quant_config(
    config: dict, quant_config: QuantizationConfig | None, component: str
) -> QuantizationConfig | None:
    """Resolve the expert before applying its checkpoint's storage contract."""
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig
    from vllm_omni.quantization.factory import resolve_quant_config_from_disk

    # Wan experts are siblings: "transformer_2" must not inherit "transformer"
    # through the generic layer-prefix resolver. Select the whole expert name.
    component_quant_config = (
        quant_config.component_configs.get(component, quant_config.default_config)
        if isinstance(quant_config, ComponentQuantizationConfig)
        else quant_config
    )
    quantization_disabled = isinstance(quant_config, ComponentQuantizationConfig) and component_quant_config is None
    resolved_quant_config = resolve_quant_config_from_disk(component_quant_config, config.get("quantization_config"))
    if quantization_disabled and resolved_quant_config is not None:
        raise ValueError(
            f"Quantization is disabled for component {component!r}, but its checkpoint declares quantization. "
            "Use a BF16 checkpoint for this component or enable its matching quantization method."
        )
    return resolved_quant_config


def create_transformer_from_config(
    config: dict,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
    *,
    component: str = "transformer",
    layer_pp_rank: int | None = None,
    layer_pp_world: int | None = None,
) -> WanTransformer3DModel:
    """Create WanTransformer3DModel from config dict.

    ``layer_pp_rank`` / ``layer_pp_world`` optionally override Omni's live PP
    group when slicing DiT blocks (Cell / Noisy PP layer groups ``G``).
    """
    kwargs: dict = {}

    if "patch_size" in config:
        kwargs["patch_size"] = tuple(config["patch_size"])
    if "num_attention_heads" in config:
        kwargs["num_attention_heads"] = config["num_attention_heads"]
    if "attention_head_dim" in config:
        kwargs["attention_head_dim"] = config["attention_head_dim"]
    if "in_channels" in config:
        kwargs["in_channels"] = config["in_channels"]
    if "out_channels" in config:
        kwargs["out_channels"] = config["out_channels"]
    if "text_dim" in config:
        kwargs["text_dim"] = config["text_dim"]
    if "freq_dim" in config:
        kwargs["freq_dim"] = config["freq_dim"]
    if "ffn_dim" in config:
        kwargs["ffn_dim"] = config["ffn_dim"]
    if "num_layers" in config:
        kwargs["num_layers"] = config["num_layers"]
    if "cross_attn_norm" in config:
        kwargs["cross_attn_norm"] = config["cross_attn_norm"]
    if "eps" in config:
        kwargs["eps"] = config["eps"]
    if "image_dim" in config:
        kwargs["image_dim"] = config["image_dim"]
    if "added_kv_proj_dim" in config:
        kwargs["added_kv_proj_dim"] = config["added_kv_proj_dim"]
    if "rope_max_seq_len" in config:
        kwargs["rope_max_seq_len"] = config["rope_max_seq_len"]
    if "pos_embed_seq_len" in config:
        kwargs["pos_embed_seq_len"] = config["pos_embed_seq_len"]

    quant_config = resolve_wan_transformer_quant_config(config, quant_config, component)
    if quant_config is not None:
        kwargs["quant_config"] = quant_config
    if prefix:
        kwargs["prefix"] = prefix
    if layer_pp_world is not None:
        kwargs["layer_pp_rank"] = 0 if layer_pp_rank is None else layer_pp_rank
        kwargs["layer_pp_world"] = layer_pp_world

    return WanTransformer3DModel(**kwargs)


def get_wan22_post_process_func(
    od_config: OmniDiffusionConfig,
):
    from diffusers.video_processor import VideoProcessor

    video_processor = VideoProcessor(vae_scale_factor=8)

    def post_process_func(
        video: torch.Tensor,
        output_type: str = "np",
        sampling_params=None,
    ):
        if sampling_params is not None and sampling_params.output_type is not None:
            output_type = sampling_params.output_type
        if output_type == "latent":
            return video
        encoded = wan_preencoded_mp4_payload(video)
        if encoded is not None:
            return encoded
        video_metadata = {}
        if sampling_params is not None and getattr(sampling_params, "enable_frame_interpolation", False):
            video, multiplier = interpolate_video_tensor(
                video,
                exp=sampling_params.frame_interpolation_exp,
                scale=sampling_params.frame_interpolation_scale,
                model_path=sampling_params.frame_interpolation_model_path,
            )
            video_metadata["video_fps_multiplier"] = multiplier
        return {
            "payload": {"video": video_processor.postprocess_video(video, output_type=output_type)},
            "metadata": {"video": video_metadata} if video_metadata else {},
        }

    return post_process_func


def get_wan22_pre_process_func(
    od_config: OmniDiffusionConfig,
):
    """Pre-process function for Wan2.2: optionally load and resize input image for I2V mode."""
    import numpy as np

    def pre_process_func(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        prompt = request.prompt
        multi_modal_data = prompt.get("multi_modal_data", {}) if not isinstance(prompt, str) else None
        raw_image = multi_modal_data.get("image", None) if multi_modal_data is not None else None
        has_image = raw_image is not None and (not isinstance(raw_image, list) or bool(raw_image))
        metadata = DiffusionRequestBatch.get_prompt_field(prompt, "wan_request_metadata")
        if metadata is not None:
            if not isinstance(metadata, dict) or metadata.get("version") != 1:
                raise ValueError("Invalid wan_request_metadata version.")
            if type(metadata.get("has_image")) is not bool:
                raise ValueError("wan_request_metadata.has_image must be a bool.")
            for dimension in ("height", "width"):
                value = metadata.get(dimension)
                if type(value) is not int or value <= 0:
                    raise ValueError(f"Invalid wan_request_metadata.{dimension}.")
                if getattr(request.sampling_params, dimension) is None:
                    setattr(request.sampling_params, dimension, value)
            has_image = metadata["has_image"]
        request.batch_compatibility_key = ("wan22_image_condition", has_image)
        if isinstance(prompt, str):
            prompt = OmniTextPrompt(prompt=prompt)
        if "additional_information" not in prompt:
            prompt["additional_information"] = {}

        if raw_image is None:
            request.prompt = prompt
            return request

        if not isinstance(raw_image, (str, PIL.Image.Image)):
            raise TypeError(
                f"""Unsupported image format {raw_image.__class__}.""",
                """Please correctly set `"multi_modal_data": {"image": <an image object or file path>, …}`""",
            )
        image = PIL.Image.open(raw_image).convert("RGB") if isinstance(raw_image, str) else raw_image

        # Calculate dimensions based on aspect ratio if not provided
        if request.sampling_params.height is None or request.sampling_params.width is None:
            # Default max area for 720P
            max_area = 720 * 1280
            aspect_ratio = image.height / image.width

            # Calculate dimensions maintaining aspect ratio
            mod_value = 16  # Must be divisible by 16
            height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
            width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value

            if request.sampling_params.height is None:
                request.sampling_params.height = height
            if request.sampling_params.width is None:
                request.sampling_params.width = width

        # Resize image to target dimensions
        image = image.resize(
            (request.sampling_params.width, request.sampling_params.height),  # type: ignore # Above has ensured that width & height are not None
            PIL.Image.Resampling.LANCZOS,
        )
        prompt["multi_modal_data"]["image"] = image  # type: ignore # key existence already checked above

        request.prompt = prompt
        return request

    return pre_process_func


_WAN_TEXT_ENCODER_OFFLOAD_PLAN = OffloadPlan(
    encoder_component_types={"text_encoder": "text_encoder"},
    encoder_block_attrs={"text_encoder": ("encoder.block",)},
    encoder_dlo_weight_replication=frozenset({"text_encoder"}),
)


class Wan22Pipeline(
    nn.Module,
    PipelineParallelMixin,
    CFGParallelMixin,
    ProgressBarMixin,
    DenoiseProgressMixin,
    DiffusionPipelineProfilerMixin,
    SupportsComponentDiscovery,
    WanLoraLoaderMixin,
):
    # Both CFG branches share latents, timestep and the active expert; UMT5
    # prompts are zero-padded back to max_sequence_length.
    supports_cfg_batching = True
    supports_request_batch = True
    _dit_modules: ClassVar[list[str]] = ["transformer", "transformer_2"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["vae"]
    # Step count forward() uses when the request leaves it unset. The model runner
    # reads it to size the cache backend's context before forward() starts. The
    # DMD checkpoint overrides it in __init__ with its fixed three transitions.
    default_num_inference_steps: int = 40
    _offload_plan = _WAN_TEXT_ENCODER_OFFLOAD_PLAN

    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
    ):
        super().__init__()
        self.od_config = od_config

        self.device = get_local_device()
        dtype = getattr(od_config, "dtype", torch.bfloat16)

        model = od_config.model
        local_files_only = os.path.exists(model)

        # Read model_index.json to detect expand_timesteps mode (for TI2V-5B)
        self.expand_timesteps = False
        self.is_dmd = False
        self.has_transformer_2 = False
        if local_files_only:
            model_index_path = os.path.join(model, "model_index.json")
            if os.path.exists(model_index_path):
                with open(model_index_path) as f:
                    model_index = json.load(f)
                    self.expand_timesteps = model_index.get("expand_timesteps", False)
                    self.is_dmd = model_index.get("_class_name") == "WanDMDPipeline"
            # Check if this is a two-stage model (MoE with transformer_2)
            transformer_2_path = os.path.join(model, "transformer_2")
            self.has_transformer_2 = os.path.exists(transformer_2_path)
        else:
            # For remote models, download and read model_index.json
            try:
                from vllm_omni.transformers_utils.repo_utils import hf_api

                model_index_path = hf_api().hf_hub_download(repo_id=model, filename="model_index.json")
                with open(model_index_path) as f:
                    model_index = json.load(f)
                    self.expand_timesteps = model_index.get("expand_timesteps", False)
                    self.is_dmd = model_index.get("_class_name") == "WanDMDPipeline"
                    # Check transformer_2 from model_index
                    transformer_2_info = model_index.get("transformer_2", [None, None])
                    self.has_transformer_2 = transformer_2_info[0] is not None
            except Exception:
                pass

        self.boundary_ratio = od_config.boundary_ratio

        # Diffusion stage role (Encode/Generation (EG) disaggregation and
        # beyond). ``resolve_diffusion_stage_role`` maps the structured
        # ``stage_role`` (falling back to the legacy ``model_stage`` string) to
        # a ``DiffusionStageRole``. ``role_loads_component`` then decides, model
        # -agnostically, which component groups this stage instantiates. Wan's
        # TI2V ENCODE stage additionally owns the image VAE encoder below.
        # ``forward`` is never called on an encode-only stage.
        self.stage_role = resolve_diffusion_stage_role(
            getattr(od_config, "stage_role", None),
            getattr(od_config, "model_stage", None),
        )
        role = self.stage_role.value
        self.encode_only = not role_loads_component(role, "dit")
        load_encoder = role_loads_component(role, "encoder")
        load_dit = role_loads_component(role, "dit")
        # Wan-specific capability; do not broaden the generic role groups for
        # other models. TI2V E owns image encoding, while G owns only DiT(s).
        load_image_encoder = self.stage_role == DiffusionStageRole.ENCODE and self.expand_timesteps
        load_vae = role_loads_component(role, "vae") or load_image_encoder
        self._conditioning_patch_size = (1, 2, 2)
        if load_image_encoder:
            config = load_transformer_config(model, "transformer", local_files_only)
            self._conditioning_patch_size = tuple(config.get("patch_size", (1, 2, 2)))

        # Determine which transformers to load based on boundary_ratio
        # boundary_ratio=1.0: only load transformer_2 (low-noise stage only)
        # boundary_ratio=0.0: only load transformer (high-noise stage only)
        # otherwise: load both transformers
        load_transformer = self.boundary_ratio != 1.0 if self.boundary_ratio is not None else True
        load_transformer_2 = self.has_transformer_2 and (
            self.boundary_ratio != 0.0 if self.boundary_ratio is not None else True
        )
        if not load_dit:
            load_transformer = False
            load_transformer_2 = False

        # Set up weights sources for transformer(s)
        self.weights_sources = []
        if load_transformer:
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=od_config.model,
                    subfolder="transformer",
                    revision=None,
                    prefix="transformer.",
                    fall_back_to_pt=True,
                )
            )
        if load_transformer_2:
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=od_config.model,
                    subfolder="transformer_2",
                    revision=None,
                    prefix="transformer_2.",
                    fall_back_to_pt=True,
                )
            )

        # See ``hub_prefetch.py`` for the transformers v5 subfolder race.
        component_subfolders = []
        if load_encoder:
            component_subfolders.extend(["tokenizer", "text_encoder"])
        if load_vae:
            component_subfolders.append("vae")
        prefetch_subfolders(
            model,
            component_subfolders,
            local_files_only=local_files_only,
        )

        # ``from_pretrained_with_prefetch`` re-prefetches and retries if the
        # cache is still half-written (the missing-shard ``OSError`` and the
        # default-``UMT5Config`` size-mismatch ``RuntimeError`` seen on multi
        # -worker HSDP / ring launches), instead of crashing the worker.
        if load_encoder:
            self.tokenizer = from_pretrained_with_prefetch(
                AutoTokenizer.from_pretrained,
                model,
                subfolder="tokenizer",
                prefetch_list=component_subfolders,
                local_files_only=local_files_only,
            )
            self.text_encoder = from_pretrained_with_prefetch(
                UMT5EncoderModel.from_pretrained,
                model,
                subfolder="text_encoder",
                prefetch_list=component_subfolders,
                local_files_only=local_files_only,
                torch_dtype=dtype,
            ).to(self.device)
        else:
            self.tokenizer = None
            self.text_encoder = None
        if not load_vae:
            self.vae = None
        else:
            self.vae = from_pretrained_with_prefetch(
                DistributedAutoencoderKLWan.from_pretrained,
                model,
                subfolder="vae",
                prefetch_list=component_subfolders,
                local_files_only=local_files_only,
                torch_dtype=dtype,
            )
            if self.stage_role != DiffusionStageRole.FULL:
                self.vae.retain_stage_components(encode=load_image_encoder)
            self.vae = self.vae.to(self.device)

        # Initialize transformers with correct config (weights loaded via load_weights)
        if load_transformer:
            transformer_config = load_transformer_config(model, "transformer", local_files_only)
            self.transformer = self._create_transformer(transformer_config, component="transformer")
        else:
            self.transformer = None

        if load_transformer_2:
            transformer_2_config = load_transformer_config(model, "transformer_2", local_files_only)
            self.transformer_2 = self._create_transformer(transformer_2_config, component="transformer_2")
        else:
            self.transformer_2 = None

        for transformer in (self.transformer, self.transformer_2):
            if transformer is not None:
                transformer.preserve_vsa_all_blocks = self.is_dmd

        # Store the active transformer config
        if load_transformer:
            self.transformer_config = self.transformer.config
        elif load_transformer_2:
            self.transformer_config = self.transformer_2.config
        elif not load_dit:
            # Encode-only and decode-only stages never run the denoise path.
            self.transformer_config = None
        else:
            raise RuntimeError("No transformer loaded")

        if self.is_dmd:
            self.default_num_inference_steps = len(FASTWAN_DMD_TIMESTEPS)
        self._sample_solver = "euler" if self.is_dmd else "unipc"
        self._flow_shift = (
            FASTWAN_DMD_SCHEDULER_SHIFT
            if self.is_dmd
            else od_config.flow_shift
            if od_config.flow_shift is not None
            else 5.0
        )
        self.scheduler = build_wan_scheduler(self._sample_solver, self._flow_shift)

        self.vae_scale_factor_temporal, self.vae_scale_factor_spatial = load_wan_vae_scale_factors(
            model, local_files_only
        )

        self._guidance_scale = None
        self._guidance_scale_2 = None
        self._num_timesteps = None
        self._current_timestep = None

        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=self.od_config.enable_diffusion_pipeline_profiler
        )
        self._denoise_graph_runner = self._build_denoise_graph_runner(od_config)

    def _build_denoise_graph_runner(self, od_config: OmniDiffusionConfig) -> GraphedForward | None:
        return build_denoise_graph_runner(
            od_config,
            self._denoise_graph_forward,
            "Wan DiT",
            refusal=None
            if type(self) is Wan22Pipeline
            else f"{type(self).__name__} is not validated with denoise graphs",
        )

    def _create_transformer(self, config: dict, component: str = "transformer") -> WanTransformer3DModel:
        """Create a transformer from a config dict. Respects od_config.quantization_config."""
        quant_config = getattr(self.od_config, "quantization_config", None)
        # Startup metadata describes the first expert, not a user policy for both.
        if getattr(self.od_config, "quantization_config_is_auto_detected", False):
            quant_config = None
        return create_transformer_from_config(
            config,
            quant_config=quant_config,
            component=component,
        )

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale is not None and self._guidance_scale > 1.0

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    def combine_cfg_noise(
        self,
        positive_noise_pred: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        negative_noise_pred: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        true_cfg_scale: float,
        cfg_normalize: bool = False,
        kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]:
        if true_cfg_scale == 1.0 and not cfg_normalize:
            if isinstance(positive_noise_pred, tuple) and len(positive_noise_pred) == 1:
                return positive_noise_pred[0]
            return positive_noise_pred
        return super().combine_cfg_noise(
            positive_noise_pred,
            negative_noise_pred,
            true_cfg_scale,
            cfg_normalize,
            kwargs,
        )

    def diffuse(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None,
        guidance_low: float,
        guidance_high: float,
        boundary_timestep: float | None,
        dtype: torch.dtype,
        attention_kwargs: dict[str, Any],
        latent_condition: torch.Tensor | None = None,
        first_frame_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        pair_mixed_cfg: bool = False,
    ) -> torch.Tensor | AsyncLatents:
        if attention_kwargs is None:
            attention_kwargs = {}
        # Checks a bound attention schedule against the actual sequence (3 steps for DMD) and returns its
        # length; None without a schedule, so unscheduled runs publish no total.
        total_steps = begin_scheduled_denoise(len(timesteps))
        sigma_scheduled = is_forward_context_available() and bool(get_forward_context().attention_sigma_schedule)
        with self.progress_bar(total=len(timesteps)) as pbar, clear_scheduled_denoise_step_on_exit(total_steps):
            for step_idx, t in enumerate(timesteps):
                self._current_timestep = t
                self.record_denoise_step(
                    step_idx,
                    t,
                    total_steps=total_steps,
                    # DMD bypasses set_timesteps and steps its fixed timesteps with the grid
                    # sigma nearest to each one, so publish that sigma.
                    sigma=(
                        self.scheduler.sigma_for_timestep(t, device="cpu").item()
                        if self.is_dmd and sigma_scheduled
                        else None
                    ),
                )

                # Select model based on timestep and boundary_ratio
                # High noise stage (t >= boundary_timestep): use transformer
                # Low noise stage (t < boundary_timestep): use transformer_2
                if boundary_timestep is not None and t < boundary_timestep:
                    # Low noise stage - always use guidance_high for this stage
                    current_guidance_scale = guidance_high
                    if self.transformer_2 is not None:
                        current_model = self.transformer_2
                    elif self.transformer is not None:
                        # Fallback to transformer if transformer_2 not loaded
                        current_model = self.transformer
                    else:
                        raise RuntimeError("No transformer available for low-noise stage")
                else:
                    # High noise stage - always use guidance_low for this stage
                    current_guidance_scale = guidance_low
                    if self.transformer is not None:
                        current_model = self.transformer
                    elif self.transformer_2 is not None:
                        # Fallback to transformer_2 if transformer not loaded
                        current_model = self.transformer_2
                    else:
                        raise RuntimeError("No transformer available for high-noise stage")

                if self.expand_timesteps and latent_condition is not None:
                    # I2V mode: blend condition with latents using mask
                    latent_model_input = (1 - first_frame_mask) * latent_condition + first_frame_mask * latents
                    latent_model_input = latent_model_input.to(dtype)

                    # Expand timesteps per patch - use floor division to match patch embedding
                    patch_size = self.transformer_config.patch_size
                    patch_height = latents.shape[3] // patch_size[1]
                    patch_width = latents.shape[4] // patch_size[2]

                    # Create mask at patch resolution (same as hidden states sequence length)
                    patch_mask = first_frame_mask[:, :, :, :: patch_size[1], :: patch_size[2]]
                    patch_mask = patch_mask[:, :, :, :patch_height, :patch_width]  # Ensure correct dimensions
                    temp_ts = (patch_mask[0][0] * t).flatten()
                    timestep = temp_ts.unsqueeze(0).expand(latents.shape[0], -1)
                else:
                    # T2V mode: standard forward
                    latent_model_input = latents.to(dtype)
                    timestep = t.expand(latents.shape[0])

                do_true_cfg = current_guidance_scale > 1.0 and negative_prompt_embeds is not None
                return_positive_only = pair_mixed_cfg and not do_true_cfg
                if return_positive_only:
                    do_true_cfg = True
                    current_guidance_scale = 1.0
                positive_kwargs = {
                    "hidden_states": latent_model_input,
                    "timestep": timestep,
                    "encoder_hidden_states": prompt_embeds,
                    "attention_kwargs": attention_kwargs,
                    "return_dict": False,
                    "current_model": current_model,
                }
                if do_true_cfg:
                    negative_kwargs = {
                        "hidden_states": latent_model_input,
                        "timestep": timestep,
                        "encoder_hidden_states": negative_prompt_embeds,
                        "attention_kwargs": attention_kwargs,
                        "return_dict": False,
                        "current_model": current_model,
                    }
                else:
                    negative_kwargs = None

                noise_pred = self.predict_noise_maybe_with_cfg(
                    do_true_cfg=do_true_cfg,
                    true_cfg_scale=current_guidance_scale,
                    positive_kwargs=positive_kwargs,
                    negative_kwargs=negative_kwargs,
                    cfg_normalize=False,
                )

                if self.is_dmd:
                    pred_clean = self.scheduler.predict_clean(noise_pred, latents, t).to(noise_pred.dtype)
                    if step_idx + 1 < len(timesteps):
                        noise = randn_tensor(
                            latents.shape,
                            generator=generator,
                            device=latents.device,
                            dtype=pred_clean.dtype,
                        )
                        latents = self.scheduler.add_noise(pred_clean, noise, timesteps[step_idx + 1])
                    else:
                        latents = pred_clean
                else:
                    latents = self.scheduler_step_maybe_with_cfg(noise_pred, t, latents, do_true_cfg)
                pbar.update()

        return latents

    def run_stage(self, batch: DiffusionRequestBatch) -> DiffusionOutput | list[DiffusionOutput]:
        """Dispatch to the computation for this pipeline's stage role.

        Centralizes diffusion disaggregation dispatch so the model runner stays
        stage-agnostic: E encodes text and optional TI2V image conditioning, G
        consumes conditioning without text/VAE encoding, and D decodes latents.
        """
        if self.stage_role == DiffusionStageRole.ENCODE:
            return self.encode_batch(batch)
        if batch.is_dummy_run():
            self._prepare_dummy_stage_payload(batch)
        if self.stage_role == DiffusionStageRole.DECODE:
            return self.decode_batch(batch)
        return self.forward(batch)

    def _prepare_dummy_stage_payload(self, batch: DiffusionRequestBatch) -> None:
        """Supply the upstream payload omitted by the engine's local warmup."""
        if self.stage_role in (DiffusionStageRole.DENOISE, DiffusionStageRole.DENOISE_DECODE):
            text_dim = self.transformer_config.text_dim
            transformer = self.transformer if self.transformer is not None else self.transformer_2
            for req in batch.requests:
                sequence_length = req.sampling_params.max_sequence_length or 512
                prompt = req.prompt if isinstance(req.prompt, dict) else {"prompt": req.prompt}
                # Per-request payloads are stacked into the batch dim downstream.
                prompt["prompt_embeds"] = torch.zeros(
                    sequence_length,
                    text_dim,
                    device=self.device,
                    dtype=transformer.dtype,
                )
                prompt["negative_prompt_embeds"] = torch.zeros_like(prompt["prompt_embeds"])
                if self.expand_timesteps:
                    height, width, frames = effective_wan_dimensions(
                        req.sampling_params,
                        self.vae_scale_factor_spatial,
                        self.vae_scale_factor_temporal,
                        self.transformer_config.patch_size,
                    )
                    has_image = self._request_image(prompt) is not None
                    prompt["wan_conditioning_metadata"] = conditioning_metadata(
                        height,
                        width,
                        frames,
                        self.vae_scale_factor_spatial,
                        self.vae_scale_factor_temporal,
                        has_image,
                    )
                    if has_image:
                        prompt["wan_image_condition"] = torch.zeros(
                            1,
                            self.transformer_config.out_channels,
                            1,
                            height // self.vae_scale_factor_spatial,
                            width // self.vae_scale_factor_spatial,
                            device=self.device,
                            dtype=torch.float32,
                        )
                req.prompt = prompt
        elif self.stage_role == DiffusionStageRole.DECODE:
            height = batch.sampling_params.height or 512
            width = batch.sampling_params.width or 512
            num_frames = batch.sampling_params.num_frames or 1
            latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
            for req in batch.requests:
                prompt = req.prompt if isinstance(req.prompt, dict) else {"prompt": req.prompt}
                # ``decode_batch`` concatenates per-request BCTHW latents.
                prompt["latents"] = torch.zeros(
                    1,
                    self.vae.config.z_dim,
                    latent_frames,
                    height // self.vae_scale_factor_spatial,
                    width // self.vae_scale_factor_spatial,
                    device=self.device,
                    dtype=self.vae.dtype,
                )
                req.prompt = prompt

    def _decode_latents(self, latents: torch.Tensor, output_type: str | None = "np") -> torch.Tensor:
        if latents.ndim != 5:
            raise ValueError(f"Wan decode expects 5-D BCTHW latents, got shape {tuple(latents.shape)}.")
        if output_type == "latent":
            return latents
        if self.vae is None:
            raise RuntimeError("Wan decode requires a loaded VAE.")

        latents = latents.to(device=self.device, dtype=self.vae.dtype)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        return self.vae.decode(latents / latents_std + latents_mean, return_dict=False)[0]

    def decode_batch(self, batch: DiffusionRequestBatch) -> list[DiffusionOutput]:
        latents_per_request: list[torch.Tensor] = []
        output_types: list[str] = []
        for req in batch.requests:
            # Connector-delivered payloads land under ``additional_information``,
            # which ``get_prompt_field`` resolves alongside top-level keys.
            latents = DiffusionRequestBatch.get_prompt_field(req.prompt, "latents")
            if not isinstance(latents, torch.Tensor):
                raise ValueError("Wan decode stage requires a tensor 'latents' payload.")
            if latents.ndim != 5:
                raise ValueError(f"Wan decode expects 5-D BCTHW latents, got shape {tuple(latents.shape)}.")
            latents_per_request.append(latents)
            output_types.append(getattr(req.sampling_params, "output_type", None) or "np")
            if resolve_wan_preencode_mp4(req.sampling_params, output_type=output_types[-1]):
                raise ValueError("preencode_mp4 is not supported by the Wan EGD decode stage yet.")

        if not latents_per_request:
            return []
        if len(set(output_types)) != 1:
            raise ValueError("Wan decode request batch requires the same output_type for all requests.")
        latent_shape = latents_per_request[0].shape[1:]
        if any(latents.shape[1:] != latent_shape for latents in latents_per_request[1:]):
            raise ValueError("Wan decode request batch requires matching latent CTHW shapes.")

        batch_sizes = [latents.shape[0] for latents in latents_per_request]
        decoded = self._decode_latents(torch.cat(latents_per_request, dim=0), output_types[0])
        if output_types[0] != "latent" and decoded.numel() == 0:
            # Distributed VAE non-owners intentionally receive an empty tensor.
            return [
                DiffusionOutput(
                    output=decoded,
                    stage_durations=self.stage_durations if hasattr(self, "stage_durations") else None,
                )
                for _ in batch.requests
            ]
        if decoded.shape[0] != sum(batch_sizes):
            raise RuntimeError(f"Wan VAE decode produced batch size {decoded.shape[0]}; expected {sum(batch_sizes)}.")
        outputs = []
        for output in torch.split(decoded, batch_sizes, dim=0):
            media = None
            if output_types[0] != "latent" and output.dim() == 5:
                media = DiffusionMediaOutput(
                    video=VideoMediaOutput(
                        tensor=output,
                        spec=VideoTensorSpec(
                            layout=VideoTensorLayout.BCTHW,
                            encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                            value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
                        ),
                    )
                )
                output = None
            outputs.append(
                DiffusionOutput(
                    output=output,
                    media=media,
                    stage_durations=self.stage_durations if hasattr(self, "stage_durations") else None,
                )
            )
        return outputs

    @staticmethod
    def _denoise_outputs(
        batch: DiffusionRequestBatch,
        latents: torch.Tensor,
        num_outputs_per_prompt: int,
        execution_facts: dict[str, Any] | None = None,
    ) -> list[DiffusionOutput]:
        if latents.ndim != 5:
            raise ValueError(f"Wan denoise expects 5-D BCTHW latents, got shape {tuple(latents.shape)}.")
        expected_batch = batch.num_reqs * num_outputs_per_prompt
        if latents.shape[0] != expected_batch:
            raise ValueError(
                f"Wan denoise produced {latents.shape[0]} latent rows for {batch.num_reqs} requests "
                f"with {num_outputs_per_prompt} outputs each; expected {expected_batch}."
            )
        return [
            DiffusionOutput(
                output=None,
                custom_output={"latents": latents[idx * num_outputs_per_prompt : (idx + 1) * num_outputs_per_prompt]},
                to_cpu=True,
                execution_facts=execution_facts,
            )
            for idx in range(batch.num_reqs)
        ]

    def encode_batch(self, batch: DiffusionRequestBatch) -> list[DiffusionOutput]:
        if batch.num_reqs == 1:
            return [self.encode(batch.requests[0])]

        # E shares only CFG enablement and text length, not generation geometry,
        # guidance magnitudes or fan-out. Image conditioning is request-local.
        validate_wan_batch_settings(
            [
                {
                    "CFG": any(
                        scale > 1.0
                        for scale in resolve_wan_guidance_scales(
                            sampling, default_guidance_scale=1.0 if self.is_dmd else 4.0
                        )
                    ),
                    "max_sequence_length": sampling.max_sequence_length or 512,
                }
                for sampling in batch.sampling_params_list
            ],
            stage="encode",
        )

        prompts: list[str] = []
        negative_prompts: list[str | None] = []
        for req in batch.requests:
            if req.prompt is None:
                raise ValueError("Prompt is required for the Wan text-encode stage.")
            prompt = req.prompt if isinstance(req.prompt, str) else req.prompt.get("prompt")
            negative_prompt = None if isinstance(req.prompt, str) else req.prompt.get("negative_prompt")
            if prompt is None:
                raise ValueError("Prompt is required for the Wan text-encode stage.")
            prompts.append(prompt)
            negative_prompts.append(negative_prompt)

        first_sampling = batch.sampling_params_list[0]
        device = self.device
        dtype = self.text_encoder.dtype
        guidance_low, guidance_high = resolve_wan_guidance_scales(
            first_sampling,
            default_guidance_scale=1.0 if self.is_dmd else 4.0,
        )
        do_classifier_free_guidance = guidance_low > 1.0 or guidance_high > 1.0

        # ``num_videos_per_prompt`` stays 1 here: the downstream diffusion stage
        # re-expands the embeddings via ``repeat_interleave`` once it collates
        # the batch, so expanding here would duplicate the fan-out.
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt=prompts,
            negative_prompt=negative_prompts,
            do_classifier_free_guidance=do_classifier_free_guidance,
            num_videos_per_prompt=1,
            max_sequence_length=first_sampling.max_sequence_length or 512,
            device=device,
            dtype=dtype,
        )

        # Emit unbatched ``(sequence_length, text_dim)`` tensors: the consuming
        # stage stacks the per-request payloads back into the batch dimension.
        outputs: list[DiffusionOutput] = []
        for idx in range(batch.num_reqs):
            custom_output: dict[str, Any] = {"prompt_embeds": prompt_embeds[idx]}
            if negative_prompt_embeds is not None:
                custom_output["negative_prompt_embeds"] = negative_prompt_embeds[idx]
            custom_output.update(self._encode_image_payload(batch.requests[idx]))
            outputs.append(DiffusionOutput(output=None, custom_output=custom_output, to_cpu=True))
        return outputs

    @staticmethod
    def _request_image(prompt):
        multi_modal_data = prompt.get("multi_modal_data", {}) if not isinstance(prompt, str) else {}
        image = (multi_modal_data or {}).get("image")
        if isinstance(image, list):
            if len(image) > 1:
                logger.warning("Received multiple images for one Wan request; using only the first image.")
            image = image[0] if image else None
        return image

    def _encode_image_payload(self, req: OmniDiffusionRequest) -> dict[str, Any]:
        if not self.expand_timesteps:
            return {}
        height, width, frames = effective_wan_dimensions(
            req.sampling_params,
            self.vae_scale_factor_spatial,
            self.vae_scale_factor_temporal,
            self._conditioning_patch_size,
        )
        image = self._request_image(req.prompt)
        metadata = conditioning_metadata(
            height,
            width,
            frames,
            self.vae_scale_factor_spatial,
            self.vae_scale_factor_temporal,
            image is not None,
        )
        payload: dict[str, Any] = {
            "wan_conditioning_metadata": metadata,
            "wan_request_metadata": {
                "version": 1,
                "height": height,
                "width": width,
                "has_image": image is not None,
            },
        }
        if image is not None:
            image_tensor = prepare_wan_image_tensor([image], height, width, self.vae_scale_factor_spatial)
            latent_condition = encode_wan_image_condition(self.vae, image_tensor, self.device)
            validate_wan_conditioning(
                latent_condition,
                metadata,
                expected=metadata,
                channels=self.vae.config.z_dim,
            )
            payload["wan_image_condition"] = latent_condition
        return payload

    def _stage_image_condition(self, batch: DiffusionRequestBatch) -> torch.Tensor | None:
        """Require an explicit TI2V contract, including for its no-image T2V path."""
        conditions = []
        has_images = []
        for req in batch.requests:
            condition = DiffusionRequestBatch.get_prompt_field(req.prompt, "wan_image_condition")
            metadata = DiffusionRequestBatch.get_prompt_field(req.prompt, "wan_conditioning_metadata")
            height, width, frames = effective_wan_dimensions(
                req.sampling_params,
                self.vae_scale_factor_spatial,
                self.vae_scale_factor_temporal,
                self.transformer_config.patch_size,
            )
            expected = conditioning_metadata(
                height,
                width,
                frames,
                self.vae_scale_factor_spatial,
                self.vae_scale_factor_temporal,
                False,
            )
            has_image = validate_wan_conditioning(
                condition,
                metadata,
                expected=expected,
                channels=self.transformer_config.out_channels,
            )
            if not has_image and self._request_image(req.prompt) is not None:
                raise ValueError("Wan image request has has_image=False in wan_conditioning_metadata.")
            has_images.append(has_image)
            if has_image:
                conditions.append(condition.to(device=self.device))
        if any(has_images) and not all(has_images):
            raise ValueError("Cannot batch Wan requests with a mix of provided and missing image conditions.")
        if conditions and any(condition.shape != conditions[0].shape for condition in conditions[1:]):
            raise ValueError("Batched wan_image_condition tensors must have matching shapes.")
        return torch.cat(conditions, dim=0) if conditions else None

    def encode(self, req: OmniDiffusionRequest) -> DiffusionOutput:
        """Encode text and optional deterministic TI2V first-frame conditioning.

        This is the "encode" stage of Encode/Generation (EG) disaggregation.
        It runs UMT5 on the prompt (and the negative prompt when CFG is
        requested) and returns the embeddings in ``DiffusionOutput.custom_output``
        so a downstream diffusion stage can consume them via ``prompt_embeds`` /
        ``negative_prompt_embeds`` and skip text encoding entirely.
        """
        if req.prompt is None:
            raise ValueError("Prompt is required for the Wan text-encode stage.")

        prompt = req.prompt if isinstance(req.prompt, str) else req.prompt.get("prompt")
        negative_prompt = None if isinstance(req.prompt, str) else req.prompt.get("negative_prompt")
        if prompt is None:
            raise ValueError("Prompt is required for the Wan text-encode stage.")

        device = self.device
        dtype = self.text_encoder.dtype

        guidance_low, guidance_high = resolve_wan_guidance_scales(
            req.sampling_params,
            default_guidance_scale=1.0 if self.is_dmd else 4.0,
        )
        do_classifier_free_guidance = guidance_low > 1.0 or guidance_high > 1.0

        # See ``encode_batch``: the fan-out to ``num_outputs_per_prompt`` belongs
        # to the downstream diffusion stage.
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
            num_videos_per_prompt=1,
            max_sequence_length=req.sampling_params.max_sequence_length or 512,
            device=device,
            dtype=dtype,
        )

        custom_output: dict[str, Any] = {"prompt_embeds": prompt_embeds[0]}
        if negative_prompt_embeds is not None:
            custom_output["negative_prompt_embeds"] = negative_prompt_embeds[0]
        custom_output.update(self._encode_image_payload(req))

        # ``to_cpu`` moves the embedding tensors off-device at construction so
        # they can cross a process / connector boundary to the decode stage
        # without pinning a CUDA/XPU context on the receiver.
        return DiffusionOutput(output=None, custom_output=custom_output, to_cpu=True)

    def _validate_generation_batch(self, batch: DiffusionRequestBatch, *, uses_text_encoder: bool) -> None:
        # Do not reuse the scheduler's raw/global key: FULL also supports direct
        # SimpleNamespace callers, rounded-equivalent dimensions and precomputed
        # embeddings. Only settings consumed from the first request belong here.
        if batch.num_reqs < 2:
            return
        settings = []
        for request in batch.requests:
            sampling = request.sampling_params
            current = {
                "height, width and num_frames": effective_wan_dimensions(
                    sampling,
                    self.vae_scale_factor_spatial,
                    self.vae_scale_factor_temporal,
                    self.transformer_config.patch_size,
                ),
                "guidance scales": resolve_wan_guidance_scales(
                    sampling, default_guidance_scale=1.0 if self.is_dmd else 4.0
                ),
                "num_outputs_per_prompt": sampling.num_outputs_per_prompt or 1,
                "boundary_ratio": resolve_wan_boundary_ratio(self.boundary_ratio, sampling),
            }
            if uses_text_encoder:
                current["max_sequence_length"] = sampling.max_sequence_length or 512
            if self.stage_role != DiffusionStageRole.DENOISE:
                current["output_type"] = sampling.output_type or "np"
            if not self.is_dmd:
                current["num_inference_steps"] = (
                    40 if sampling.num_inference_steps is None else sampling.num_inference_steps
                )
                current["sample_solver"] = resolve_wan_sample_solver(request, default=self._sample_solver)
                current["flow_shift"] = resolve_wan_flow_shift(request, self.od_config)
            settings.append(current)
        validate_wan_batch_settings(settings, stage="generation")

    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        sampling_params_list = req.sampling_params_list
        common = sampling_params_list[0]
        disaggregated = self.stage_role in (DiffusionStageRole.DENOISE, DiffusionStageRole.DENOISE_DECODE)
        if disaggregated:
            for request_prompt in req.prompts:
                positive = DiffusionRequestBatch.get_prompt_field(request_prompt, "prompt_embeds")
                negative = DiffusionRequestBatch.get_prompt_field(request_prompt, "negative_prompt_embeds")
                if not isinstance(positive, torch.Tensor) or positive.ndim != 2:
                    raise ValueError("Wan generation stage requires 2-D 'prompt_embeds' from the encode stage.")
                if negative is not None and (
                    not isinstance(negative, torch.Tensor) or negative.shape != positive.shape
                ):
                    raise ValueError("Wan 'negative_prompt_embeds' must match the per-request prompt_embeds shape.")
        prompt_texts = [prompt if isinstance(prompt, str) else (prompt.get("prompt") or "") for prompt in req.prompts]
        negative_prompts = [
            None if isinstance(prompt, str) else prompt.get("negative_prompt") for prompt in req.prompts
        ]
        prompt_fields = DiffusionRequestBatch.collate_prompt_field_map(
            req.prompts,
            {
                "prompt_embeds": None,
                "negative_prompt_embeds": None,
            },
        )
        prompt_embeds = prompt_fields["prompt_embeds"]
        negative_prompt_embeds = prompt_fields["negative_prompt_embeds"]
        guidance_low, guidance_high = resolve_wan_guidance_scales(
            common,
            default_guidance_scale=1.0 if self.is_dmd else 4.0,
        )
        self._validate_generation_batch(
            req,
            uses_text_encoder=not disaggregated
            and (prompt_embeds is None or (negative_prompt_embeds is None and max(guidance_low, guidance_high) > 1.0)),
        )
        prompt: list[str] | None = prompt_texts if prompt_embeds is None else None
        negative_prompt: list[str] | None = None
        if negative_prompt_embeds is None and any(value is not None for value in negative_prompts):
            negative_prompt = [value or "" for value in negative_prompts]

        if prompt is not None and not all(prompt):
            raise ValueError("Prompt is required for Wan2.2 generation when prompt_embeds are not provided.")

        height, width, num_frames = effective_wan_dimensions(
            common,
            self.vae_scale_factor_spatial,
            self.vae_scale_factor_temporal,
            self.transformer_config.patch_size,
        )
        if self.is_dmd:
            # The checkpoint was distilled for these three transitions. Ignore
            # request-level step counts, including the engine's 1-step warmup.
            num_steps = len(FASTWAN_DMD_TIMESTEPS)
        else:
            num_steps = (
                self.default_num_inference_steps if common.num_inference_steps is None else common.num_inference_steps
            )

        output_type = common.output_type or "np"
        preencode_mp4 = resolve_wan_preencode_mp4(common, output_type=output_type)
        preencode_batch_frames = resolve_wan_preencode_batch_frames(common) if preencode_mp4 else 17
        num_outputs_per_prompt = common.num_outputs_per_prompt or 1
        attention_kwargs: dict | None = None

        if disaggregated and (guidance_low > 1.0 or guidance_high > 1.0) and negative_prompt_embeds is None:
            raise ValueError("Wan generation stage requires 'negative_prompt_embeds' when CFG is enabled.")
        stage_condition = self._stage_image_condition(req) if disaggregated and self.expand_timesteps else None

        # record guidance for properties
        self._guidance_scale = guidance_low
        self._guidance_scale_2 = guidance_high

        # Prefer engine-configured boundary_ratio, but allow per-request fallback.
        boundary_ratio = resolve_wan_boundary_ratio(self.boundary_ratio, common, warn_context="T2V")

        # validate shapes
        self.check_inputs(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            guidance_scale_2=guidance_high if boundary_ratio is not None else None,
            boundary_ratio=boundary_ratio,
        )

        device = self.device
        # Get dtype from whichever transformer is loaded
        if self.transformer is not None:
            dtype = self.transformer.dtype
        elif self.transformer_2 is not None:
            dtype = self.transformer_2.dtype
        else:
            if disaggregated:
                raise RuntimeError("Wan generation stage requires a loaded DiT.")
            # Fallback to text_encoder dtype if no transformer loaded
            dtype = self.text_encoder.dtype

        generator = req.collate_request_generators(num_outputs_per_prompt, None)
        request_latents = req.collate_request_tensors("latents", None)

        if DEBUG_PERF:
            # Sync GPU before timing to ensure accurate measurements
            current_omni_platform.synchronize()
            _t_pipeline_start = time.perf_counter()
            _t_text_enc_start = _t_pipeline_start
        do_classifier_free_guidance = guidance_low > 1.0 or guidance_high > 1.0
        if prompt_embeds is None:
            prompt_embeds, negative_prompt_embeds = self.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=do_classifier_free_guidance,
                num_videos_per_prompt=num_outputs_per_prompt,
                max_sequence_length=common.max_sequence_length or 512,
                device=device,
                dtype=dtype,
            )
        else:
            prompt_embeds = prompt_embeds.to(device=device, dtype=dtype)
            prompt_embeds = prompt_embeds.repeat_interleave(num_outputs_per_prompt, dim=0)
            if negative_prompt_embeds is not None:
                negative_prompt_embeds = negative_prompt_embeds.to(device=device, dtype=dtype)
                negative_prompt_embeds = negative_prompt_embeds.repeat_interleave(num_outputs_per_prompt, dim=0)
            elif do_classifier_free_guidance:
                _, negative_prompt_embeds = self.encode_prompt(
                    prompt=[""] * req.num_reqs,
                    negative_prompt=negative_prompt,
                    do_classifier_free_guidance=True,
                    num_videos_per_prompt=num_outputs_per_prompt,
                    max_sequence_length=common.max_sequence_length or 512,
                    device=device,
                    dtype=dtype,
                )

        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_text_enc_ms = (time.perf_counter() - _t_text_enc_start) * 1000

        flow_shift = self._flow_shift
        if self.is_dmd:
            timesteps = torch.tensor(FASTWAN_DMD_TIMESTEPS, device=device, dtype=torch.float32)
        else:
            first_request = req.requests[0]
            sample_solver = resolve_wan_sample_solver(first_request, default=self._sample_solver)
            flow_shift = resolve_wan_flow_shift(first_request, self.od_config)
            if sample_solver != self._sample_solver or abs(flow_shift - self._flow_shift) > 1e-6:
                self.scheduler = build_wan_scheduler(sample_solver, flow_shift)
                self._sample_solver = sample_solver
                self._flow_shift = flow_shift

            if sample_solver == "unipc":
                self.scheduler.set_timesteps(num_steps, device=device, shift=flow_shift)
            else:
                self.scheduler.set_timesteps(num_steps, device=device)
                flow_shift = self._flow_shift
            timesteps = self.scheduler.timesteps
            # Bound sigma windows read these sigmas at every step; reject unusable ones before the first forward.
            check_scheduler_sigmas(self.scheduler.sigmas)
        self._num_timesteps = len(timesteps)
        boundary_timestep = None
        if boundary_ratio is not None:
            boundary_timestep = boundary_ratio * self.scheduler.config.num_train_timesteps
        refresh_cache_for_denoise_schedule(self, timesteps, boundary_timestep)
        do_cfg = guidance_low > 1.0 and negative_prompt_embeds is not None
        do_cfg_2 = guidance_high > 1.0 and negative_prompt_embeds is not None
        pair_mixed_cfg = False
        if (
            do_cfg != do_cfg_2
            and (self.transformer is None or self.transformer_2 is None)
            and boundary_timestep is not None
            and getattr(self, "_cache_dit_refresh_for_schedule", None) is not None
        ):
            first_steps = int((timesteps >= boundary_timestep).sum())
            pair_mixed_cfg = 0 < first_steps < len(timesteps)
            do_cfg = do_cfg_2 = (do_cfg and first_steps > 0) or (do_cfg_2 and first_steps < len(timesteps))
        set_wan_cache_cfg(self, do_cfg, do_cfg_2)

        if DEBUG_PERF:
            _t_latent_prep_start = time.perf_counter()
        # G never opens media or invokes a VAE encoder; original controls may
        # remain on the request for handoff/debugging without being consumed.
        images = [] if disaggregated else [self._request_image(prompt) for prompt in req.prompts]

        latent_condition = None
        first_frame_mask = None

        if self.expand_timesteps and (stage_condition is not None or any(image is not None for image in images)):
            if not disaggregated and not all(image is not None for image in images):
                raise ValueError("Cannot batch Wan requests with a mix of provided and missing image conditions.")
            if not disaggregated:
                image_tensor = prepare_wan_image_tensor(images, height, width, self.vae_scale_factor_spatial)
                # Preserve FULL's batch/fan-out and RNG order: noise first,
                # then posterior mode on the repeated image batch.
                image_tensor = image_tensor.repeat_interleave(num_outputs_per_prompt, dim=0)

            # Use out_channels for noise latents (not in_channels which includes condition)
            num_channels_latents = self.transformer_config.out_channels
            batch_size = prompt_embeds.shape[0]

            # Prepare noise latents
            latents = self.prepare_latents(
                batch_size=batch_size,
                num_channels_latents=num_channels_latents,
                height=height,
                width=width,
                num_frames=num_frames,
                dtype=torch.float32,
                device=device,
                generator=generator,
                latents=request_latents,
            )

            if disaggregated:
                latent_condition = stage_condition.repeat_interleave(num_outputs_per_prompt, dim=0)
                expected_shape = (
                    batch_size,
                    num_channels_latents,
                    (num_frames - 1) // self.vae_scale_factor_temporal + 1,
                    height // self.vae_scale_factor_spatial,
                    width // self.vae_scale_factor_spatial,
                )
                if tuple(latents.shape) != expected_shape:
                    raise ValueError(f"Wan noise latents must match image conditioning: expected {expected_shape}.")
            else:
                latent_condition = encode_wan_image_condition(self.vae, image_tensor, device)
            first_frame_mask = wan_first_frame_mask(latents)
        else:
            # T2V mode: standard latent preparation
            num_channels_latents = self.transformer_config.in_channels
            latents = self.prepare_latents(
                batch_size=prompt_embeds.shape[0],
                num_channels_latents=num_channels_latents,
                height=height,
                width=width,
                num_frames=num_frames,
                dtype=torch.float32,
                device=device,
                generator=generator,
                latents=request_latents,
            )
        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_latent_prep_ms = (time.perf_counter() - _t_latent_prep_start) * 1000

        if attention_kwargs is None:
            attention_kwargs = {}

        if req.num_reqs > 1:
            logger.info(
                "[WanRequestBatch] denoise requests=%d latent_batch=%d steps=%d shape=%s",
                req.num_reqs,
                latents.shape[0],
                len(timesteps),
                tuple(latents.shape[1:]),
            )

        if DEBUG_PERF:
            _t_denoise_start = time.perf_counter()
        latents = self.diffuse(
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            guidance_low=guidance_low,
            guidance_high=guidance_high,
            boundary_timestep=boundary_timestep,
            dtype=dtype,
            attention_kwargs=attention_kwargs,
            latent_condition=latent_condition,
            first_frame_mask=first_frame_mask,
            generator=generator,
            pair_mixed_cfg=pair_mixed_cfg,
        )

        # Wan2.2 is prone to out of memory errors when predicting large videos
        # so we empty the cache here to avoid OOM before vae decoding.
        # Skipped on multi-rank XPU: oneCCL keeps peer IPC handles of freed
        # collective buffers, so emptying the cache there pins memory instead.
        release_denoise_graphs_after_denoise(self.od_config, getattr(self, "_denoise_graph_runner", None))
        if current_omni_platform.is_available():
            empty_cache_between_requests()
        self._current_timestep = None
        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_denoise_ms = (time.perf_counter() - _t_denoise_start) * 1000

        # For I2V mode: blend final latents with condition
        if self.expand_timesteps and latent_condition is not None:
            latents = (1 - first_frame_mask) * latent_condition + first_frame_mask * latents

        execution_facts = {"flow_shift": flow_shift}
        if self.stage_role == DiffusionStageRole.DENOISE:
            return self._denoise_outputs(req, latents, num_outputs_per_prompt, execution_facts=execution_facts)

        if DEBUG_PERF:
            _t_decode_start = time.perf_counter()
        media = None
        if output_type == "latent":
            output = latents
        else:
            latents = latents.to(self.vae.dtype)
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latents.device, latents.dtype
            )
            latents = latents / latents_std + latents_mean
            if preencode_mp4:
                output = decode_to_mp4(
                    self.vae,
                    latents,
                    fps=resolve_wan_output_fps(common),
                    batch_frames=preencode_batch_frames,
                    video_codec_options=resolve_wan_video_codec_options(common),
                )
            else:
                decoded = self.vae.decode(latents, return_dict=False)[0]
                # Distributed VAE decode uses broadcast_result=False, so only the
                # output-owning rank receives the full [B, C, T, H, W] video; other
                # ranks get an empty placeholder. Emit typed media only from the
                # owning rank and keep the placeholder on the legacy output field, so
                # the media batch-dimension check in split_diffusion_output_by_request
                # does not trip on every non-owner rank. Under pipeline parallelism a
                # non-decoding stage receives None from the PP decode wrapper.
                if decoded is not None and decoded.dim() == 5:
                    output = None
                    media = DiffusionMediaOutput(
                        video=VideoMediaOutput(
                            tensor=decoded,
                            spec=VideoTensorSpec(
                                layout=VideoTensorLayout.BCTHW,
                                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
                            ),
                        )
                    )
                else:
                    output = decoded

        if DEBUG_PERF:
            current_omni_platform.synchronize()
            _t_decode_ms = (time.perf_counter() - _t_decode_start) * 1000
            _t_pipeline_wall_ms = (time.perf_counter() - _t_pipeline_start) * 1000
            _t_stages_sum = _t_text_enc_ms + _t_latent_prep_ms + _t_denoise_ms + _t_decode_ms

            if _is_rank_zero():
                logger.info(
                    "Pipeline stage timing summary: "
                    "TextEncoding=%.2f ms, LatentPreparation=%.2f ms, "
                    "Denoising=%.2f ms (%d steps), Decoding=%.2f ms, "
                    "StagesSum=%.2f ms, PipelineWall=%.2f ms, Unaccounted=%.2f ms",
                    _t_text_enc_ms,
                    _t_latent_prep_ms,
                    _t_denoise_ms,
                    len(timesteps),
                    _t_decode_ms,
                    _t_stages_sum,
                    _t_pipeline_wall_ms,
                    _t_pipeline_wall_ms - _t_stages_sum,
                )

        return split_diffusion_output_by_request(
            DiffusionOutput(
                output=output,
                media=media,
                stage_durations=self.stage_durations if hasattr(self, "stage_durations") else None,
                execution_facts=execution_facts,
            ),
            req,
            num_outputs_per_prompt=num_outputs_per_prompt,
        )

    def predict_noise(
        self,
        current_model: nn.Module | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | IntermediateTensors:
        """
        Forward pass through transformer to predict noise.

        Args:
            current_model: The transformer model to use (transformer or transformer_2)
            **kwargs: Arguments to pass to the transformer

        Returns:
            Predicted noise tensor or IntermediateTensors on non-last PP stages.
        """
        if current_model is None:
            current_model = self.transformer
        if getattr(self, "_denoise_graph_runner", None) is not None:
            # By name: the graph keys on primitive values, and each expert gets its own graph.
            component = "transformer_2" if current_model is self.transformer_2 else "transformer"
            return self._denoise_graph_runner(component=component, **kwargs)
        result = current_model(**kwargs)
        return result if isinstance(result, IntermediateTensors) else result[0]

    def _denoise_graph_forward(self, component: str, **kwargs: Any) -> torch.Tensor:
        return getattr(self, component)(**kwargs)[0]

    def encode_prompt(
        self,
        prompt: str | list[str],
        negative_prompt: str | list[str] | None = None,
        do_classifier_free_guidance: bool = True,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        device = device or self.device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt_clean = [self._prompt_clean(p) for p in prompt]
        batch_size = len(prompt_clean)

        text_inputs = self.tokenizer(
            prompt_clean,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(ids.to(device), mask.to(device)).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0
        )

        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        negative_prompt_embeds = None
        if do_classifier_free_guidance:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
            negative_prompt = [p or "" for p in negative_prompt]
            neg_text_inputs = self.tokenizer(
                [self._prompt_clean(p) for p in negative_prompt],
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            ids_neg, mask_neg = neg_text_inputs.input_ids, neg_text_inputs.attention_mask
            seq_lens_neg = mask_neg.gt(0).sum(dim=1).long()
            negative_prompt_embeds = self.text_encoder(ids_neg.to(device), mask_neg.to(device)).last_hidden_state
            negative_prompt_embeds = negative_prompt_embeds.to(dtype=dtype, device=device)
            negative_prompt_embeds = [u[:v] for u, v in zip(negative_prompt_embeds, seq_lens_neg)]
            negative_prompt_embeds = torch.stack(
                [
                    torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
                    for u in negative_prompt_embeds
                ],
                dim=0,
            )
            negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_videos_per_prompt, 1)
            negative_prompt_embeds = negative_prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        return prompt_embeds, negative_prompt_embeds

    @staticmethod
    def _prompt_clean(text: str) -> str:
        return " ".join(text.strip().split())

    def prepare_latents(
        self,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        num_frames: int,
        dtype: torch.dtype | None,
        device: torch.device | None,
        generator: torch.Generator | list[torch.Generator] | None,
        latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if latents is not None:
            return latents.to(device=device, dtype=dtype)

        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        shape = (
            batch_size,
            num_channels_latents,
            num_latent_frames,
            int(height) // self.vae_scale_factor_spatial,
            int(width) // self.vae_scale_factor_spatial,
        )
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(f"Generator list length {len(generator)} does not match batch size {batch_size}.")
        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        return latents

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str] | None:
        if self.encode_only:
            # Encode-only stage: the UMT5 text encoder is fully loaded via
            # ``from_pretrained`` in ``__init__`` and there are no DiT/VAE
            # weight sources for this stage. Return ``None`` so the loader skips
            # its strict coverage check (which would otherwise flag the
            # pre-loaded ``text_encoder.*`` params as "not initialized").
            return None
        return load_wan_weights_with_optional_gate(self, weights)

    def check_inputs(
        self,
        prompt,
        negative_prompt,
        height,
        width,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        guidance_scale_2=None,
        boundary_ratio=None,
    ):
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 16 but are {height} and {width}.")

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and "
                f"`negative_prompt_embeds`: {negative_prompt_embeds}. "
                "Please make sure to only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
        elif negative_prompt is not None and (
            not isinstance(negative_prompt, str) and not isinstance(negative_prompt, list)
        ):
            raise ValueError(f"`negative_prompt` has to be of type `str` or `list` but is {type(negative_prompt)}")

        if boundary_ratio is None and guidance_scale_2 is not None:
            raise ValueError("`guidance_scale_2` is only supported when `boundary_ratio` is set.")


# ---------------------------------------------------------------------------
# DMD2-distilled variant
# ---------------------------------------------------------------------------


class WanT2VDMD2Pipeline(DMD2PipelineMixin, Wan22Pipeline):
    """Wan 2.x T2V pipeline for FastGen DMD2-distilled models."""

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__(od_config=od_config, prefix=prefix)
        self.__init_dmd2__()
