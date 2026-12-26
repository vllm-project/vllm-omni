# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from diffusers' pipeline_qwenimage21.py (Qwen-Image 2.1 T2I + image-conditioned generation).

import copy
import dataclasses
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F
from diffusers.image_processor import VaeImageProcessor
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from diffusers.utils.torch_utils import randn_tensor
from torch import nn
from transformers import AutoConfig, AutoModelForImageTextToText, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from vllm.model_executor.models.utils import AutoWeightsLoader

from vllm_omni.diffusion.cache.cachedit import set_separate_cfg
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_qwenimage21 import (
    DistributedAutoencoderKLQwenImage21,
)
from vllm_omni.diffusion.distributed.text_encoder_tp import maybe_shard_text_encoder
from vllm_omni.diffusion.distributed.ulysses_transport import AUTO, NCCL
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.forward_context import (
    get_forward_context,
    is_forward_context_available,
    override_forward_context,
    set_forward_context_denoise_step_idx,
)
from vllm_omni.diffusion.lora.loader import QwenImageLoraLoaderMixin
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch, prefetch_subfolders
from vllm_omni.diffusion.model_metadata import QWEN_IMAGE_21_MAX_INPUT_IMAGES
from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import (
    calculate_shift,
    retrieve_timesteps,
)
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit import (
    calculate_dimensions,
    retrieve_latents,
)
from vllm_omni.diffusion.models.qwen_image_21.cfg_parallel import QwenImage21CFGParallelMixin
from vllm_omni.diffusion.models.qwen_image_21.decode_graph import decode_graph_config_eligible
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    QwenImage21KVCache,
    QwenImage21Transformer2DModel,
)
from vllm_omni.diffusion.models.utils import create_transformers_model
from vllm_omni.diffusion.offloader.config import OffloadStrategy, offload_enabled, resolve_offload_strategy
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.prompt_utils import (
    validate_prompt_sequence_lengths,
)
from vllm_omni.diffusion.utils.size_utils import (
    normalize_min_aligned_size,
)
from vllm_omni.diffusion.utils.tf_utils import get_transformer_config_kwargs
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch, split_diffusion_output_by_request
from vllm_omni.inputs.data import OmniTextPrompt
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import resolve_component_quant_config
from vllm_omni.quantization.component_config import resolve_encoder_quant_config

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.worker.input_batch import InputBatch
    from vllm_omni.diffusion.worker.utils import StepRequestState

from vllm_omni.model_executor.model_loader.weight_utils import (
    download_weights_from_hf_specific,
)

logger = logging.getLogger(__name__)

# Target area (in pixels) used to derive the output size from a condition
# image's aspect ratio and to resize condition images before encoding.
OUTPUT_RESOLUTION = 1024
DEFAULT_NUM_INFERENCE_STEPS = 50

# Re-export the shared metadata value locally so this pipeline keeps a nearby,
# descriptive constant for validation without becoming the source of truth.
MAX_QWEN_IMAGE_21_INPUT_IMAGES = QWEN_IMAGE_21_MAX_INPUT_IMAGES

# Prompt scaffold the checkpoint was trained with. The strings live at module
# scope because the admission path sizes a prompt during pre-processing, before
# any pipeline object exists, and must agree with the prompt encoder.
QWEN_IMAGE_21_IMAGE_PLACEHOLDER = "<image1><|vision_start|><|image_pad|><|vision_end|>"
QWEN_IMAGE_21_SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
QWEN_IMAGE_21_T2I_PROMPT_TEMPLATE = (
    f"<|im_start|>system\n{QWEN_IMAGE_21_SYSTEM_PROMPT}<|im_end|>\n"
    f"<|im_start|>user\n{{}}<|im_end|>\n"
    f"<|im_start|>assistant\n"
)
QWEN_IMAGE_21_TI2I_PROMPT_TEMPLATE = (
    f"<|im_start|>system\n{QWEN_IMAGE_21_SYSTEM_PROMPT}<|im_end|>\n"
    f"<|im_start|>user\n{QWEN_IMAGE_21_IMAGE_PLACEHOLDER}{{}}<|im_end|>\n"
    f"<|im_start|>assistant\n"
)


def qwen_image_21_prompt_text(prompt: str, num_images: int) -> str:
    """VLM prompt string for *prompt* carrying *num_images* condition images.

    Shared by pre-processing (which only sizes the prompt) and by the prompt
    encoder (which tokenizes it), so both agree on what its length depends on.
    """
    if num_images <= 0:
        return QWEN_IMAGE_21_T2I_PROMPT_TEMPLATE.format(prompt)
    placeholders = QWEN_IMAGE_21_IMAGE_PLACEHOLDER
    for index in range(2, num_images + 1):
        placeholders += f" <image{index}><|vision_start|><|image_pad|><|vision_end|>"
    template = QWEN_IMAGE_21_TI2I_PROMPT_TEMPLATE.replace(QWEN_IMAGE_21_IMAGE_PLACEHOLDER, placeholders)
    return template.format(prompt)


# Keyed by model path; ``None`` marks a checkpoint whose ``processor`` subfolder
# cannot be read (unit tests that stub the directory, text-encoder-only setups).
_PROMPT_TOKENIZER_CACHE: dict[str, Any | None] = {}
_PROMPT_TOKENIZER_WARNED: set[str] = set()


def resolve_qwen_image_21_tokenizer(model: str | None):
    """Tokenizer used to size prompts, resolved once per model path.

    Returns ``None`` when it cannot be loaded, in which case callers fall back
    to a length-agnostic batch key instead of failing the request.
    """
    if model is None:
        return None
    if model in _PROMPT_TOKENIZER_CACHE:
        return _PROMPT_TOKENIZER_CACHE[model]
    tokenizer = None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, subfolder="processor", local_files_only=os.path.isdir(model))
    except Exception as exc:  # any load failure degrades to the length-agnostic key
        if model not in _PROMPT_TOKENIZER_WARNED:
            _PROMPT_TOKENIZER_WARNED.add(model)
            logger.warning(
                "Qwen-Image-2.1 prompt tokenizer unavailable for %s (%s); request batches keep the "
                "length-agnostic compatibility key.",
                model,
                exc,
            )
    _PROMPT_TOKENIZER_CACHE[model] = tokenizer
    return tokenizer


@contextmanager
def _transformer_config(od_config: OmniDiffusionConfig) -> Iterator[OmniDiffusionConfig]:
    """Default CUDA Ulysses to NCCL while building Qwen attention, preserving the worker's requested backend."""
    parallel = od_config.parallel_config
    if (
        parallel.ulysses_degree > 1
        and parallel.ulysses_a2a_backend == AUTO
        and parallel.ulysses_overlap_chunks == 0
        and current_omni_platform.is_cuda()
        and is_forward_context_available()
    ):
        local = copy.copy(od_config)
        local.parallel_config = copy.copy(parallel)
        local.parallel_config.ulysses_a2a_backend = NCCL
        logger.info("Using NCCL for Qwen-Image-2.1 CUDA Ulysses (auto, overlap disabled)")
        context = dataclasses.replace(get_forward_context(), omni_diffusion_config=local)
        with override_forward_context(context):
            yield local
    else:
        yield od_config


def _read_vae_scale_factor(od_config: OmniDiffusionConfig) -> int:
    """Read the VAE spatial compression ratio from the checkpoint's vae/config.json."""
    model_name = od_config.model
    if os.path.exists(model_name):
        model_path = model_name
    else:
        model_path = download_weights_from_hf_specific(model_name, None, ["*"])
    vae_config_path = os.path.join(model_path, "vae/config.json")
    with open(vae_config_path) as f:
        vae_config = json.load(f)
    # The architecture compresses 2x spatially per downsampling stage (one per
    # `temperal_downsample` entry), e.g. 16x for Qwen-Image 2.1. The shipped
    # `scale_factor_spatial` (8) under-reports it, so prefer the
    # architecture-derived value.
    if "temperal_downsample" in vae_config:
        return 2 ** len(vae_config["temperal_downsample"])
    if vae_config.get("scale_factor_spatial"):
        return int(vae_config["scale_factor_spatial"])
    return 16


def _resolve_text_encoder_quant_config(
    quant_config: "QuantizationConfig | None",
) -> "QuantizationConfig | None":
    """Resolve the text-encoder slice of a global or per-component quant config.

    Pre-quantized formats (modelopt, svdquant, ...) require serialized scale
    tensors the BF16 text-encoder checkpoint does not ship, so they are stripped
    and the encoder stays in checkpoint precision.
    """
    resolved = resolve_component_quant_config(quant_config, "text_encoder")
    return resolve_encoder_quant_config(resolved)


# Subtrees of the HF Qwen3-VL text encoder that must stay in checkpoint
# precision: the vision tower (condition-image encoding is numerically
# sensitive) and the LM head (unused — the pipeline reads hidden states).
_TEXT_ENCODER_QUANT_EXCLUDED_PREFIXES = ("model.visual", "lm_head")


def _exclude_text_encoder_subtrees_from_quant(
    quant_config: "QuantizationConfig | None",
) -> "QuantizationConfig | None":
    """Keep the vision tower and LM head in checkpoint precision.

    Uses the config's standard ``ignored_layers`` mechanism, with substring
    matching so the prefixes cover whole subtrees (same convention as the
    DiT's ``_enable_pattern_ignored_layers``).
    """
    if quant_config is None:
        return None
    if not hasattr(quant_config, "ignored_layers"):
        logger.warning(
            "Quantization config %s has no ignored_layers; the Qwen3-VL vision tower "
            "and LM head cannot be excluded from quantization.",
            type(quant_config).__name__,
        )
        return quant_config
    config = copy.copy(quant_config)
    config.ignored_layers = [*config.ignored_layers, *_TEXT_ENCODER_QUANT_EXCLUDED_PREFIXES]
    if hasattr(config, "ignored_layers_match_mode"):
        config.ignored_layers_match_mode = "substring"
    return config


def get_qwen_image_21_pre_process_func(
    od_config: OmniDiffusionConfig,
):
    """Pre-processing function for QwenImage21Pipeline.

    Reads condition images from ``request.prompt["multi_modal_data"]["image"]``
    (single image or list), resizes them once for both the vision-language
    prompt encoder and the VAE, and stores the results under
    ``prompt["additional_information"]``. Pure text-to-image requests (no
    image) pass through unchanged.
    """
    vae_scale_factor = _read_vae_scale_factor(od_config)
    image_processor = VaeImageProcessor(vae_scale_factor=vae_scale_factor, do_convert_rgb=True)
    # The Qwen-Image 2.1 VAE is RGBA (in/out_channels=4): condition images get an
    # opaque alpha channel unless the input already carries one.
    vae_image_processor = VaeImageProcessor(vae_scale_factor=vae_scale_factor)
    sample_sigmas = (getattr(od_config, "extras", None) or {}).get("sample_sigmas")

    tokenizer = resolve_qwen_image_21_tokenizer(getattr(od_config, "model", None))
    # A request batch right-pads every prompt to the longest one. The padded
    # positions make the decode attention mask ragged, which costs the decode
    # steps their captured CUDA graph (see decode_graph.register_prefill), so
    # on a graph-enabled serve the batch key carries the VLM text length and
    # wave-mates stay padding-free. Eager serves keep the padding-friendly key.
    padding_is_cheap = not decode_graph_config_eligible(od_config)

    def _prompt_token_count(prompt_text: str, num_images: int) -> int | None:
        """VLM text-token count of the templated prompt, or None when unsized."""
        if padding_is_cheap or tokenizer is None:
            return None
        return len(tokenizer(qwen_image_21_prompt_text(prompt_text or " ", num_images))["input_ids"])

    def _negative_token_count(num_images: int, prompt_obj, true_cfg_scale) -> tuple[bool, int | None] | None:
        """Negative-prompt presence and token count when true CFG is actually used.

        ``None`` means CFG is off. The presence bit distinguishes an omitted
        prompt (which disables CFG at execution) from an explicitly empty one.
        """
        if true_cfg_scale is None or float(true_cfg_scale) <= 1.0:
            return None
        negative_text = prompt_obj.get("negative_prompt") if hasattr(prompt_obj, "get") else None
        if negative_text is None:
            # An omitted negative prompt disables true CFG, while an explicitly
            # empty one still enables the negative-prompt path at execution.
            return (False, 0)
        # encode_prompt normalizes an empty prompt to a single space before
        # tokenization; size that same text so admission matches execution.
        return (True, _prompt_token_count(negative_text or " ", num_images))

    def _length_key_tail(num_images: int, prompt_obj, true_cfg_scale) -> tuple:
        positive = _prompt_token_count(prompt_obj["prompt"], num_images)
        negative = _negative_token_count(num_images, prompt_obj, true_cfg_scale)
        if positive is None:
            # Keep positive-length grouping disabled when padding is cheap or
            # the tokenizer is unavailable, but preserve CFG compatibility.
            return (None, negative)
        return (positive, negative)

    def _to_pil(image: Any) -> PIL.Image.Image:
        if isinstance(image, PIL.Image.Image):
            return image
        if isinstance(image, str):
            return PIL.Image.open(image)
        if isinstance(image, torch.Tensor):
            arr = image.detach().cpu()
            if arr.dim() == 3 and arr.shape[0] in (1, 3, 4):
                arr = arr.permute(1, 2, 0)
            arr = (arr * 255).round().to(torch.uint8) if arr.dtype.is_floating_point else arr
            arr = arr.numpy()
            if arr.shape[-1] == 1:
                arr = arr.squeeze(-1)
            return PIL.Image.fromarray(arr)
        if isinstance(image, np.ndarray):
            return PIL.Image.fromarray(image)
        raise TypeError(f"Unsupported condition image type: {type(image)}")

    def pre_process_func(
        request: OmniDiffusionRequest,
    ):
        """Pre-process requests for QwenImage21Pipeline."""
        request.allow_mixed_step_phases = False
        if request.sampling_params.true_cfg_scale is None:
            request.sampling_params.true_cfg_scale = 1.0
        # Request-level sigmas may arrive via whitelisted extra-body params,
        # which the serving layer stores in ``extra_args`` rather than the
        # typed field (same convention as LTX2). Hoist them so the pipeline
        # sees the explicit override before the preset grid is injected.
        if request.sampling_params.sigmas is None:
            extra_sigmas = (request.sampling_params.extra_args or {}).get("sigmas")
            if extra_sigmas is not None:
                request.sampling_params.sigmas = [float(s) for s in extra_sigmas]
        # Inject the model-level sampling grid as request sigmas so the
        # step scheduler and cache refresh resolve the total step count from
        # len(sigmas). prepare_timesteps applies the same grid as a fallback
        # for paths that bypass this hook; request-level sigmas always win.
        if request.sampling_params.sigmas is None and sample_sigmas:
            request.sampling_params.sigmas = list(sample_sigmas)
        true_cfg_scale = request.sampling_params.true_cfg_scale
        prompt = request.prompt
        multi_modal_data = prompt.get("multi_modal_data", {}) if not isinstance(prompt, str) else None
        raw_image = multi_modal_data.get("image", None) if multi_modal_data is not None else None
        if isinstance(prompt, str):
            prompt = OmniTextPrompt(prompt=prompt)
        if "additional_information" not in prompt:
            prompt["additional_information"] = {}

        if isinstance(raw_image, tuple):
            raw_image = list(raw_image)
        if raw_image is None or (isinstance(raw_image, list) and len(raw_image) == 0):
            request.batch_compatibility_key = (
                "qwen_image_21",
                (),
                *_length_key_tail(0, prompt, true_cfg_scale),
            )
            request.prompt = prompt
            return request

        if not isinstance(raw_image, list):
            raw_image = [raw_image]
        if len(raw_image) > MAX_QWEN_IMAGE_21_INPUT_IMAGES:
            raise ValueError(
                f"Received {len(raw_image)} input images. "
                f"At most {MAX_QWEN_IMAGE_21_INPUT_IMAGES} images are supported by this model."
            )
        images = [_to_pil(im) for im in raw_image]

        # One resize feeds both the text encoder and the VAE.
        input_image_sizes = []
        prompt_images = []
        vae_images = []
        for img in images:
            image_width, image_height = img.size
            input_width, input_height = calculate_dimensions(
                OUTPUT_RESOLUTION * OUTPUT_RESOLUTION, image_width / image_height
            )
            input_image_sizes.append((input_width, input_height))
            prompt_images.append(image_processor.resize(img, height=input_height, width=input_width))
            vae_images.append(
                vae_image_processor.preprocess(img.convert("RGBA"), height=input_height, width=input_width).unsqueeze(2)
            )

        # The generated image derives its aspect ratio from the last condition image.
        last_width, last_height = images[-1].size
        calculated_width, calculated_height = calculate_dimensions(
            OUTPUT_RESOLUTION * OUTPUT_RESOLUTION, last_width / last_height
        )
        height = request.sampling_params.height or calculated_height
        width = request.sampling_params.width or calculated_width
        height, width = normalize_min_aligned_size(height, width, vae_scale_factor * 2)
        request.sampling_params.height = height
        request.sampling_params.width = width

        prompt["additional_information"]["prompt_image"] = prompt_images
        prompt["additional_information"]["vae_images"] = vae_images
        prompt["additional_information"]["input_image_sizes"] = input_image_sizes
        prompt["additional_information"]["calculated_height"] = calculated_height
        prompt["additional_information"]["calculated_width"] = calculated_width
        request.batch_compatibility_key = (
            "qwen_image_21",
            tuple(input_image_sizes),
            *_length_key_tail(len(images), prompt, true_cfg_scale),
        )
        request.prompt = prompt
        return request

    return pre_process_func


def get_qwen_image_21_post_process_func(
    od_config: OmniDiffusionConfig,
):
    """Post-processing function for QwenImage21Pipeline."""
    vae_scale_factor = _read_vae_scale_factor(od_config)
    image_processor = VaeImageProcessor(vae_scale_factor=vae_scale_factor)

    def to_pil(image: torch.Tensor) -> list[PIL.Image.Image]:
        if (
            isinstance(image, torch.Tensor)
            and image.device.type == "cuda"
            and torch.version.hip is None
            and image.dtype == torch.bfloat16
            and not image.requires_grad
            and image.ndim == 4
            and image.shape[1] == 4
        ):
            # Match VaeImageProcessor: denormalize in the input dtype, then
            # round to the nearest even integer in FP32 before converting to bytes.
            pixels = image_processor.postprocess(image, output_type="pt").float().mul_(255).round_().to(torch.uint8)
            return [PIL.Image.fromarray(array) for array in pixels.permute(0, 2, 3, 1).contiguous().cpu().numpy()]
        return image_processor.postprocess(image)

    def post_process_func(
        images: torch.Tensor | dict[str, Any],
    ):
        if isinstance(images, dict) and isinstance(images.get("payload"), dict):
            payload = dict(images["payload"])
            image_payload = payload.get("image")
            if image_payload is None:
                raise ValueError("Qwen-Image 2.1 postprocess expected payload['image'] in output envelope.")
            payload["image"] = to_pil(image_payload)
            metadata = images.get("metadata") or {}
            return {
                "payload": payload,
                "metadata": metadata if isinstance(metadata, dict) else {},
            }
        return to_pil(images)

    return post_process_func


class QwenImage21Pipeline(
    nn.Module,
    QwenImage21CFGParallelMixin,
    DiffusionPipelineProfilerMixin,
    SupportsComponentDiscovery,
    QwenImageLoraLoaderMixin,
):
    """Text-to-image and image-conditioned generation with Qwen-Image 2.1.

    Prompt and condition images are encoded together by a Qwen3-VL model, so a
    condition image occupies the vision slots the encoder reserved for it and
    the transformer sees one interleaved text/image sequence.
    """

    supports_request_batch = True
    supports_step_execution: ClassVar[bool] = True
    # Cache-DiT can skip repeated blocks while the transformer keeps its own
    # prefix KV cache; other cache backends are still rejected for this pipeline.
    supports_cache_dit = True
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["vae"]

    @property
    def _offload_plan(self) -> OffloadPlan | None:
        """Opt static single-device inference into CPU master reuse."""
        config = self.od_config
        if (
            resolve_offload_strategy(config) is OffloadStrategy.MODEL_LEVEL
            and (current_omni_platform.is_npu() or (current_omni_platform.is_cuda() and config.enforce_eager))
            and config.parallel_config.world_size == 1
            and config.parallel_config.text_encoder_tp_size == 1
            and config.quantization_config is None
            and not config.lora_path
            and config.lora_application == "runtime"
            and config.weight_transfer_config is None
            and not config.enable_sleep_mode
            and config.cache_backend in (None, "none")
        ):
            return OffloadPlan(immutable_component_paths=frozenset({"transformer", "text_encoder"}))
        return None

    def release_captured_graphs(self) -> None:
        """Drop decode graphs before sleep level 2 discards their capture storage.

        The runner looks this up on the pipeline, not on the transformer.
        """
        self._prompt_embedding_cache = OrderedDict()
        transformer = getattr(self, "transformer", None)
        release = getattr(transformer, "release_captured_graphs", None)
        if callable(release):
            release()

    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
    ):
        super().__init__()
        self.od_config = od_config
        self.parallel_config = od_config.parallel_config
        # Model-level sampling grid from model_index.json (diffusers PR
        # 14950): when the request carries no explicit sigmas, this grid
        # drives the schedule and its length decides the step count.
        sample_sigmas = od_config.extras.get("sample_sigmas")
        self.sample_sigmas = [float(s) for s in sample_sigmas] if sample_sigmas else None
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=od_config.model,
                subfolder="transformer",
                revision=None,
                prefix="transformer.",
                fall_back_to_pt=True,
            )
        ]

        self.device = get_local_device()
        model = od_config.model
        # Check if model is a local path
        local_files_only = os.path.isdir(model)

        # Guard against transformers v5 multi-worker race on partial subfolder
        # shard sets (see pipeline_qwen_image_edit_plus, Buildkite #1043).
        qwen_subfolders = ["scheduler", "text_encoder", "vae", "processor"]
        prefetch_subfolders(
            model,
            qwen_subfolders,
            local_files_only=local_files_only,
        )

        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            model, subfolder="scheduler", local_files_only=local_files_only
        )
        # Unlike the 2.0 T2I pipeline, the vision tower is required: condition
        # images are encoded jointly with the prompt by the VLM.
        text_encoder_quant_config = _resolve_text_encoder_quant_config(od_config.quantization_config)
        if text_encoder_quant_config is None:
            self.text_encoder = from_pretrained_with_prefetch(
                Qwen3VLForConditionalGeneration.from_pretrained,
                model,
                subfolder="text_encoder",
                prefetch_list=qwen_subfolders,
                local_files_only=local_files_only,
            )
            # Shard on CPU (no-op unless text_encoder_tp_size > 1) before moving to device.
            self.text_encoder = maybe_shard_text_encoder(self.text_encoder, od_config).to(self.device)
        else:
            if od_config.parallel_config.text_encoder_tp_size > 1:
                raise ValueError(
                    "Qwen-Image-2.1: --text-encoder-tp-size > 1 is not supported with a quantized text encoder"
                )
            # Quantized path: build the HF model on meta, swap its nn.Linear
            # modules for vLLM quantizable linears, and stream the weights
            # through the pipeline loader (same integration as Z-Image). The
            # encoder-scoped quant config rides on a copied od_config so the
            # shared create_transformers_model signature stays untouched.
            text_encoder_config = AutoConfig.from_pretrained(
                model, subfolder="text_encoder", local_files_only=local_files_only
            )
            encoder_od_config = dataclasses.replace(
                od_config,
                quantization_config=_exclude_text_encoder_subtrees_from_quant(text_encoder_quant_config),
            )
            self.text_encoder = create_transformers_model(
                AutoModelForImageTextToText,
                encoder_od_config,
                hf_config=text_encoder_config,
            ).to(self.device)
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=model,
                    subfolder="text_encoder",
                    revision=None,
                    prefix="text_encoder.",
                )
            )
        self.vae = from_pretrained_with_prefetch(
            DistributedAutoencoderKLQwenImage21.from_pretrained,
            model,
            subfolder="vae",
            prefetch_list=qwen_subfolders,
            local_files_only=local_files_only,
        ).to(self.device)
        transformer_kwargs = get_transformer_config_kwargs(od_config.tf_model_config, QwenImage21Transformer2DModel)
        with _transformer_config(od_config) as transformer_config:
            self.transformer = QwenImage21Transformer2DModel(
                od_config=transformer_config,
                quant_config=resolve_component_quant_config(od_config.quantization_config, "transformer"),
                **transformer_kwargs,
            )
        self.processor = from_pretrained_with_prefetch(
            Qwen3VLProcessor.from_pretrained,
            model,
            subfolder="processor",
            prefetch_list=qwen_subfolders,
            local_files_only=local_files_only,
        )

        self.stage = None

        # The VAE compresses 16x spatially and the transformer consumes latents
        # unpatched, so one token covers a 16x16 pixel tile.
        self.vae_scale_factor = 16
        self.latent_channels = self.vae.config.z_dim if getattr(self, "vae", None) else 64

        self.sys_prompt = QWEN_IMAGE_21_SYSTEM_PROMPT
        # The prompt is built as a raw template string and passed straight to
        # `self.processor(text=..., images=...)`, rather than going through
        # `apply_chat_template`: the two tokenize differently and the checkpoint
        # expects this one. The "<image1>..." vision prefix only appears in
        # the image-conditioned template.
        self.prompt_template_t2i = QWEN_IMAGE_21_T2I_PROMPT_TEMPLATE
        self.prompt_template_ti2i = QWEN_IMAGE_21_TI2I_PROMPT_TEMPLATE
        # Number of leading system-role tokens to drop from the hidden states.
        # Derived from the tokenized system message rather than hardcoded, so it
        # tracks the processor's template.
        sys_message = [{"role": "system", "content": [{"type": "text", "text": self.sys_prompt}]}]
        sys_tokens = self.processor.apply_chat_template(sys_message, tokenize=True, return_dict=False)
        self._drop_idx = len(sys_tokens[0])
        self._img_token_id = self.processor.tokenizer.encode("<|image_pad|>")[0]
        self._max_length = 8192

        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=self.od_config.enable_diffusion_pipeline_profiler
        )

    def check_inputs(
        self,
        prompt,
        height,
        width,
        negative_prompt=None,
        max_sequence_length=None,
    ):
        if height % (self.vae_scale_factor * 2) != 0 or width % (self.vae_scale_factor * 2) != 0:
            logger.warning(
                f"`height` and `width` have to be divisible by {self.vae_scale_factor * 2} "
                f"but are {height} and {width}. Dimensions will be resized accordingly"
            )

        if prompt is None:
            raise ValueError("Provide `prompt`. Cannot leave `prompt` undefined.")
        elif not isinstance(prompt, str) and not isinstance(prompt, list):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")

        if max_sequence_length is not None and max_sequence_length > self._max_length:
            raise ValueError(
                f"`max_sequence_length` cannot be greater than {self._max_length} but is {max_sequence_length}"
            )

    def _extract_masked_hidden(self, hidden_states: torch.Tensor, mask: torch.Tensor):
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        split_result = torch.split(selected, valid_lengths.tolist(), dim=0)

        return split_result

    @staticmethod
    def _downsample_image_pad_tokens(
        hidden_states_list,
        image_pad_mask_list,
        expected_slots_list,
        image_sizes_list,
    ):
        """Reconcile each contiguous ``<|image_pad|>`` run with one slot per 2x2 latent group.

        The transformer's joint sequence reserves one vision-language token slot for every 2x2 group
        of latent tokens and expands each slot 4x when substituting the latent embeddings, so a
        condition image resized to ``W x H`` pixels needs exactly ``(H // 16) * (W // 16) // 4``
        slots in ``img_mask``.

        A standard Qwen3-VL processor (patch=16, merge=2) already emits exactly that many tokens per
        image, so the run is kept unchanged (identity). A processor without spatial merging (merge=1)
        emits 4x as many; those runs are folded by keeping the first token of every 4 consecutive
        tokens. Any other count raises: if an official checkpoint's processor tokenizes differently,
        this is the place to adjust.

        Args:
            hidden_states_list: Per-sample hidden states (after `drop_idx`, before padding).
            image_pad_mask_list: Per-sample bool masks marking the processor's image tokens.
            expected_slots_list: Per-sample list of expected slot counts, one per condition image.
            image_sizes_list: Per-sample list of `(width, height)` pixel sizes, for error messages.

        Returns:
            `tuple` of `(out_hs, out_mask)`, same per-sample list structure as the inputs.
        """
        out_hs, out_mask = [], []
        for hidden_state, pad_mask, expected_slots, image_sizes in zip(
            hidden_states_list, image_pad_mask_list, expected_slots_list, image_sizes_list
        ):
            pad_indices = torch.where(pad_mask)[0]
            runs: list[tuple[int, int]] = []  # contiguous image-token runs, inclusive (start, end)
            if len(pad_indices) > 0:
                run_start = pad_indices[0].item()
                prev = run_start
                for idx in pad_indices[1:].tolist():
                    if idx != prev + 1:
                        runs.append((run_start, prev))
                        run_start = idx
                    prev = idx
                runs.append((run_start, prev))

            if len(runs) != len(expected_slots):
                raise ValueError(
                    f"Prompt encodes {len(runs)} condition-image token run(s) but "
                    f"{len(expected_slots)} condition image(s) were provided (sizes: {image_sizes})."
                )
            if not runs:
                out_hs.append(hidden_state)
                out_mask.append(pad_mask)
                continue

            keep = ~pad_mask
            for (run_start, run_end), expected, size in zip(runs, expected_slots, image_sizes):
                run_len = run_end - run_start + 1
                if run_len == expected:
                    # Standard Qwen3-VL processor (patch=16, merge=2): already one
                    # token per 2x2 latent group.
                    keep[run_start : run_end + 1] = True
                elif run_len == expected * 4:
                    # Processor without spatial merging (merge=1): fold every 4
                    # consecutive tokens into the first one.
                    keep[run_start : run_end + 1 : 4] = True
                else:
                    raise ValueError(
                        f"Condition image resized to {size[0]}x{size[1]} produced {run_len} image tokens from the "
                        f"processor, but the transformer expects {expected} slots (one per 2x2 latent group) or "
                        f"{expected * 4} unmerged tokens. If the official checkpoint's processor tokenizes "
                        "differently, adjust `_downsample_image_pad_tokens` accordingly."
                    )
            out_hs.append(hidden_state[keep])
            out_mask.append(pad_mask[keep])
        return out_hs, out_mask

    def _get_qwen_prompt_embeds(
        self,
        prompt: str | list[str] = None,
        images_per_prompt: list[list[PIL.Image.Image] | None] | None = None,
        max_sequence_length: int | None = None,
        prompt_name: str = "prompt",
    ):
        """Encode prompts (and optional per-prompt condition images) with the Qwen3-VL encoder.

        Returns:
            `tuple` of `(prompt_embeds, encoder_attention_mask, image_pad_mask)`, all padded to the
            batch's maximum (post-downsample) sequence length. `image_pad_mask` is `True` at the
            vision-language image slots.
        """
        dtype = self.text_encoder.dtype
        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [" " if not p else p for p in prompt]

        has_images = images_per_prompt is not None and any(images_per_prompt)
        if not has_images:
            txt = [qwen_image_21_prompt_text(e, 0) for e in prompt]
        else:
            if images_per_prompt is None or len(images_per_prompt) != len(prompt):
                raise ValueError("`images_per_prompt` must align with `prompt`.")
            txt = []
            condition_pil_per_prompt: list[list[PIL.Image.Image]] = []
            for t, images in zip(prompt, images_per_prompt):
                images = [
                    img if isinstance(img, PIL.Image.Image) else PIL.Image.fromarray(img) for img in (images or [])
                ]
                condition_pil_per_prompt.append(images)
                txt.append(qwen_image_21_prompt_text(t, len(images)))
            condition_pil_list = []
            for images in condition_pil_per_prompt:
                for img in images:
                    if img.mode == "RGBA":
                        white = PIL.Image.new("RGB", img.size, (255, 255, 255))
                        white.paste(img, mask=img.getchannel("A"))
                        img = white
                    condition_pil_list.append(img)

        # Validate only the user prompt contribution against the text budget;
        # image placeholder expansion happens later inside the processor.
        template_tokens = self.processor.tokenizer(
            [self.prompt_template_t2i.format("")],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        txt_tokens = self.processor.tokenizer(
            txt,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        validate_prompt_sequence_lengths(
            txt_tokens.attention_mask,
            max_sequence_length=max_sequence_length or self._max_length,
            supported_max_sequence_length=self._max_length,
            prompt_name=prompt_name,
            baseline_attention_mask=template_tokens.attention_mask,
            error_context="after applying the Qwen-Image 2.1 prompt template",
        )

        processor_kwargs: dict[str, Any] = {
            "text": txt,
            "padding": True,
            "padding_side": "left",
            "return_tensors": "pt",
        }
        if has_images:
            processor_kwargs["images"] = condition_pil_list
        model_inputs = self.processor(**processor_kwargs).to(self.device)

        forward_kwargs: dict[str, Any] = {
            "input_ids": model_inputs.input_ids,
            "attention_mask": model_inputs.attention_mask,
            "output_hidden_states": True,
            # Conditioning needs all pre-norm hidden states, but neither full
            # vocabulary logits at each image token nor an autoregressive cache.
            "logits_to_keep": 1,
            "use_cache": False,
        }
        if has_images and hasattr(model_inputs, "pixel_values"):
            forward_kwargs.update(
                pixel_values=model_inputs.pixel_values,
                image_grid_thw=model_inputs.image_grid_thw,
            )
        # transformers>=5 Qwen3-VL computes multimodal RoPE from the token type
        # ids the processor emits alongside input_ids.
        if getattr(model_inputs, "mm_token_type_ids", None) is not None:
            forward_kwargs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

        text_model = getattr(self.text_encoder.model, "language_model", self.text_encoder.model)
        handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
        try:
            outputs = self.text_encoder(**forward_kwargs)
        finally:
            handle.remove()
        hidden_states = outputs.hidden_states[-1]

        split_hidden_states = list(self._extract_masked_hidden(hidden_states, model_inputs.attention_mask))
        split_hidden_states = [e[self._drop_idx :] for e in split_hidden_states]

        image_pad_mask = [
            (sample_ids[sample_mask.bool()] == self._img_token_id)
            for sample_ids, sample_mask in zip(model_inputs.input_ids, model_inputs.attention_mask)
        ]
        image_pad_mask = [e[self._drop_idx :] for e in image_pad_mask]

        if has_images:
            # Expected slot counts: one VLM token slot per 2x2 group of latent
            # tokens, i.e. (H // vae_scale_factor) * (W // vae_scale_factor) // 4
            # for a condition image resized to W x H pixels.
            expected_slots = [
                [(img.height // self.vae_scale_factor) * (img.width // self.vae_scale_factor) // 4 for img in images]
                for images in condition_pil_per_prompt
            ]
            image_sizes = [[img.size for img in images] for images in condition_pil_per_prompt]
            split_hidden_states, image_pad_mask = self._downsample_image_pad_tokens(
                split_hidden_states, image_pad_mask, expected_slots, image_sizes
            )

        attn_mask_list = [torch.ones(e.size(0), dtype=torch.long, device=e.device) for e in split_hidden_states]
        max_seq_len = max(e.size(0) for e in split_hidden_states)
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in split_hidden_states]
        )
        encoder_attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attn_mask_list]
        )
        image_pad_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), dtype=torch.bool)]) for u in image_pad_mask]
        )

        prompt_embeds = prompt_embeds.to(dtype=dtype)

        return prompt_embeds, encoder_attention_mask, image_pad_mask

    def encode_prompt(
        self,
        prompt: str | list[str],
        images_per_prompt: list[list[PIL.Image.Image] | None] | None = None,
        num_images_per_prompt: int = 1,
        max_sequence_length: int | None = None,
        prompt_name: str = "prompt",
    ):
        r"""

        Args:
            prompt (`str` or `list[str]`):
                prompt to be encoded
            images_per_prompt (`list[list[PIL.Image.Image]]`, *optional*):
                Per-prompt condition images, encoded jointly with the prompt.
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
        """
        prompt = [prompt] if isinstance(prompt, str) else prompt
        cacheable = (
            len(prompt) == 1
            and isinstance(prompt[0], str)
            and not (images_per_prompt is not None and any(images_per_prompt))
            and not torch.is_grad_enabled()
            and not self.text_encoder.training
            and not getattr(self.od_config, "lora_config", None)
            and not offload_enabled(self.od_config)
        )
        cache = getattr(self, "_prompt_embedding_cache", None)
        if cache is None or not cacheable:
            cache = self._prompt_embedding_cache = OrderedDict()
        key = (
            (
                tuple(prompt),
                max_sequence_length,
                prompt_name,
                id(self.text_encoder),
                id(self.processor),
                self.text_encoder.dtype,
                str(self.device),
                self.prompt_template_t2i,
                self._drop_idx,
            )
            if cacheable
            else None
        )
        encoded = cache.get(key) if cacheable else None
        if encoded is None:
            encoded = self._get_qwen_prompt_embeds(
                prompt,
                images_per_prompt,
                max_sequence_length=max_sequence_length,
                prompt_name=prompt_name,
            )
            size = sum(t.numel() * t.element_size() for t in encoded)
            if cacheable and size <= 16 * 1024 * 1024:
                cache[key] = encoded
                while (
                    len(cache) > 16
                    or sum(t.numel() * t.element_size() for entry in cache.values() for t in entry) > 16 * 1024 * 1024
                ):
                    cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        prompt_embeds, prompt_embeds_mask, image_pad_mask = encoded

        # Request-major expansion (A,A,B,B). ``repeat`` on the 2D masks would
        # prepend a dimension and reshape to A,B,A,B — wrong pairing with embeds.
        prompt_embeds = prompt_embeds.repeat_interleave(num_images_per_prompt, dim=0)
        prompt_embeds_mask = prompt_embeds_mask.repeat_interleave(num_images_per_prompt, dim=0)
        image_pad_mask = image_pad_mask.repeat_interleave(num_images_per_prompt, dim=0)

        return prompt_embeds, prompt_embeds_mask, image_pad_mask

    @staticmethod
    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        # 2.1 consumes latents unpatched, so packing is a plain spatial flatten.
        return latents.view(batch_size, num_channels_latents, height * width).transpose(1, 2)

    @staticmethod
    def _unpack_latents(latents, height, width, vae_scale_factor):
        batch_size, _, channels = latents.shape
        height = 2 * (int(height) // (vae_scale_factor * 2))
        width = 2 * (int(width) // (vae_scale_factor * 2))
        latents = latents.transpose(1, 2).reshape(batch_size, channels, 1, height, width)
        return latents

    @staticmethod
    def _append_target_slots(image_pad_mask: torch.Tensor, num_target_tokens: int) -> torch.Tensor:
        """Append one True slot per 2x2 group of target-image tokens to the VLM image-slot mask."""
        target_slots = torch.ones(
            [image_pad_mask.shape[0], num_target_tokens // 4],
            dtype=image_pad_mask.dtype,
            device=image_pad_mask.device,
        )
        return torch.cat([image_pad_mask, target_slots], dim=1)

    def _encode_vae_image(self, image: torch.Tensor, generator: torch.Generator):
        if isinstance(generator, list):
            image_latents = [
                retrieve_latents(self.vae.encode(image[i : i + 1]), generator=generator[i], sample_mode="argmax")
                for i in range(image.shape[0])
            ]
            image_latents = torch.cat(image_latents, dim=0)
        else:
            image_latents = retrieve_latents(self.vae.encode(image), generator=generator, sample_mode="argmax")
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.latent_channels, 1, 1, 1)
            .to(image_latents.device, image_latents.dtype)
        )
        latents_std = (
            torch.tensor(self.vae.config.latents_std)
            .view(1, self.latent_channels, 1, 1, 1)
            .to(image_latents.device, image_latents.dtype)
        )
        image_latents = (image_latents - latents_mean) / latents_std

        return image_latents

    def prepare_latents(
        self,
        vae_images: list[torch.Tensor] | None,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        height = 2 * (int(height) // (self.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.vae_scale_factor * 2))

        image_latents = None
        if vae_images is not None:
            all_image_latents = []
            for image in vae_images:
                image = image.to(device=device, dtype=dtype)
                encoded = image if image.shape[1] == self.latent_channels else self._encode_vae_image(image, generator)
                if batch_size > encoded.shape[0]:
                    if batch_size % encoded.shape[0] != 0:
                        raise ValueError(
                            f"Cannot duplicate `image` of batch size {encoded.shape[0]} to {batch_size} text prompts."
                        )
                    encoded = encoded.repeat_interleave(batch_size // encoded.shape[0], dim=0)
                image_latent_height, image_latent_width = encoded.shape[3:]
                all_image_latents.append(
                    self._pack_latents(
                        encoded, batch_size, num_channels_latents, image_latent_height, image_latent_width
                    )
                )
            image_latents = torch.cat(all_image_latents, dim=1)

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            shape = (batch_size, 1, num_channels_latents, height, width)
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            latents = self._pack_latents(latents, batch_size, num_channels_latents, height, width)
        else:
            latents = latents.to(device=device, dtype=dtype)

        return latents, image_latents

    def prepare_timesteps(self, num_inference_steps, sigmas, image_seq_len):
        if sigmas is None:
            sigmas = getattr(self, "sample_sigmas", None)
        if sigmas is None:
            sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device=self.device,
            sigmas=sigmas,
            mu=mu,
        )
        return timesteps, num_inference_steps

    @property
    def attention_kwargs(self):
        return self._attention_kwargs

    @property
    def default_num_inference_steps(self):
        """Step count used when the request carries no explicit schedule.

        A model-level sampling grid wins; otherwise this matches the 50-step
        default that ``forward()`` resolves and the model runner refreshes for.
        """
        sample_sigmas = getattr(self, "sample_sigmas", None)
        if sample_sigmas is not None:
            return len(sample_sigmas)
        return DEFAULT_NUM_INFERENCE_STEPS

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    @property
    def interrupt(self):
        return self._interrupt

    def _extract_prompts(self, prompts):
        """Extract prompt and negative_prompt from OmniPromptType list."""
        prompt = [p if isinstance(p, str) else (p.get("prompt") or "") for p in prompts] or None
        if all(isinstance(p, str) or p.get("negative_prompt") is None for p in prompts):
            negative_prompt = None
        elif prompts:
            negative_prompt = ["" if isinstance(p, str) else (p.get("negative_prompt") or "") for p in prompts]
        else:
            negative_prompt = None
        return prompt, negative_prompt

    @staticmethod
    def _extract_request_images(prompts) -> list[dict[str, Any]]:
        """Pull per-request condition-image data staged by the pre-process func."""
        per_request = []
        for p in prompts:
            info = p.get("additional_information", {}) if isinstance(p, dict) else {}
            per_request.append(
                {
                    "prompt_images": info.get("prompt_image"),
                    "vae_images": info.get("vae_images"),
                    "input_image_sizes": info.get("input_image_sizes"),
                }
            )
        return per_request

    def _prepare_generation_context(
        self,
        *,
        prompt,
        negative_prompt,
        height,
        width,
        num_inference_steps,
        sigmas,
        num_images_per_prompt,
        generator,
        true_cfg_scale,
        max_sequence_length,
        per_request_images: list[dict[str, Any]],
        latents=None,
        attention_kwargs=None,
    ):
        """Shared preparation logic for forward() and prepare_encode().

        Validates inputs, encodes prompts (jointly with condition images),
        VAE-encodes condition images, prepares latents and timesteps, and
        returns all intermediate values as a dict.
        """
        self.check_inputs(
            prompt,
            height,
            width,
            negative_prompt,
            max_sequence_length,
        )

        self._attention_kwargs = attention_kwargs or {}
        self._current_timestep = None
        self._interrupt = False

        batch_size = len(prompt)

        has_neg_prompt = negative_prompt is not None
        do_true_cfg = true_cfg_scale > 1 and has_neg_prompt
        self.check_cfg_parallel_validity(true_cfg_scale, has_neg_prompt)
        if true_cfg_scale > 1 and not has_neg_prompt:
            logger.warning(
                f"true_cfg_scale is passed as {true_cfg_scale}, but classifier-free guidance is not enabled since no "
                f"negative_prompt is provided."
            )
        elif true_cfg_scale <= 1 and has_neg_prompt:
            logger.warning(
                "negative_prompt is passed but classifier-free guidance is not enabled since true_cfg_scale <= 1"
            )

        images_per_prompt = [entry["prompt_images"] for entry in per_request_images]
        has_images = any(images_per_prompt)
        if has_images and not all(images_per_prompt):
            raise ValueError(
                "Cannot batch a mix of image-conditioned and text-to-image requests; "
                "the transformer's joint sequence requires a shared layout."
            )

        prompt_embeds, prompt_embeds_mask, image_pad_mask = self.encode_prompt(
            prompt=prompt,
            images_per_prompt=images_per_prompt if has_images else None,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
        )
        if do_true_cfg:
            negative_prompt_embeds, negative_prompt_embeds_mask, negative_image_pad_mask = self.encode_prompt(
                prompt=negative_prompt,
                images_per_prompt=images_per_prompt if has_images else None,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                prompt_name="negative_prompt",
            )
        else:
            negative_prompt_embeds = None
            negative_prompt_embeds_mask = None
            negative_image_pad_mask = None

        # Collate condition images per input slot across requests. Batched VAE
        # encoding requires every request to share the same per-slot sizes.
        vae_images_batched = None
        input_image_sizes: list[tuple[int, int]] = []
        if has_images:
            num_slots = len(per_request_images[0]["vae_images"])
            for entry in per_request_images:
                if entry["input_image_sizes"] != per_request_images[0]["input_image_sizes"]:
                    raise ValueError(
                        "All image-conditioned requests in a batch must share condition image sizes "
                        "(the transformer's joint sequence requires a shared layout)."
                    )
            input_image_sizes = per_request_images[0]["input_image_sizes"] or []
            vae_images_batched = [
                torch.cat([entry["vae_images"][slot] for entry in per_request_images], dim=0)
                for slot in range(num_slots)
            ]

        num_channels_latents = self.transformer.in_channels
        latents, image_latents = self.prepare_latents(
            vae_images_batched,
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            self.device,
            generator,
            latents,
        )

        img_shapes = [
            [
                *[(1, h // self.vae_scale_factor, w // self.vae_scale_factor) for w, h in input_image_sizes],
                (1, height // self.vae_scale_factor, width // self.vae_scale_factor),
            ]
        ] * batch_size

        timesteps, num_inference_steps = self.prepare_timesteps(
            num_inference_steps,
            sigmas,
            latents.shape[1],
        )
        self._num_timesteps = len(timesteps)

        # The transformer's `img_mask` spans the joint sequence, so append one
        # slot per 2x2 group of target latents.
        img_mask = self._append_target_slots(image_pad_mask, latents.shape[1])
        if do_true_cfg:
            negative_img_mask = self._append_target_slots(negative_image_pad_mask, latents.shape[1])
        else:
            negative_img_mask = None

        return {
            "prompt_embeds": prompt_embeds,
            "prompt_embeds_mask": prompt_embeds_mask,
            "negative_prompt_embeds": negative_prompt_embeds,
            "negative_prompt_embeds_mask": negative_prompt_embeds_mask,
            "image_pad_mask": image_pad_mask,
            "negative_image_pad_mask": negative_image_pad_mask,
            "img_mask": img_mask,
            "negative_img_mask": negative_img_mask,
            "latents": latents,
            "image_latents": image_latents,
            "img_shapes": img_shapes,
            "timesteps": timesteps,
            "do_true_cfg": do_true_cfg,
        }

    def _decode_latents(
        self,
        latents: torch.Tensor,
        height: int,
        width: int,
        output_type: str = "pil",
    ) -> DiffusionOutput:
        """Decode latents, completing PIL's device transfer before the next CUDA graph capture."""
        if output_type == "latent":
            return DiffusionOutput(
                output=latents,
                stage_durations=self.stage_durations if hasattr(self, "stage_durations") else None,
            )

        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = latents.to(self.vae.dtype)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            torch.tensor(self.vae.config.latents_std)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents * latents_std + latents_mean
        image = self.vae.decode(latents, return_dict=False)[0][:, :, 0]
        if output_type == "pil" and image.is_cuda and self.transformer.enable_cuda_graph_decode:
            image = image.cpu()
        return DiffusionOutput(
            output=image,
            stage_durations=self.stage_durations if hasattr(self, "stage_durations") else None,
        )

    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        sampling_params_list = req.sampling_params_list
        common_sampling_params = sampling_params_list[0]
        prompt, negative_prompt = self._extract_prompts(req.prompts)
        per_request_images = self._extract_request_images(req.prompts)

        height = common_sampling_params.height or OUTPUT_RESOLUTION
        width = common_sampling_params.width or OUTPUT_RESOLUTION
        height, width = normalize_min_aligned_size(height, width, self.vae_scale_factor * 2)
        num_inference_steps = common_sampling_params.num_inference_steps or DEFAULT_NUM_INFERENCE_STEPS
        sigmas = common_sampling_params.sigmas
        max_sequence_length = common_sampling_params.max_sequence_length or self._max_length
        num_images_per_prompt = (
            common_sampling_params.num_outputs_per_prompt if common_sampling_params.num_outputs_per_prompt > 0 else 1
        )
        generator = req.collate_request_generators(num_images_per_prompt, None)
        latents = req.collate_request_tensors("latents", None)
        true_cfg_scale = (
            common_sampling_params.true_cfg_scale if common_sampling_params.true_cfg_scale is not None else 1.0
        )
        output_type = common_sampling_params.output_type or "pil"

        # Batch homogeneity decides the attention path: a homogeneous batch
        # (same condition-image count and sizes per request) can use the
        # piecewise-span backend; heterogeneous batches take the dense 4D mask.
        signatures = [
            (
                len(entry["vae_images"] or []),
                tuple(entry["input_image_sizes"] or ()),
            )
            for entry in per_request_images
        ]
        homogeneous = all(sig == signatures[0] for sig in signatures)
        attention_kwargs = {"attn_path": "auto" if homogeneous else "mask"}

        ctx = self._prepare_generation_context(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            sigmas=sigmas,
            num_images_per_prompt=num_images_per_prompt,
            generator=generator,
            true_cfg_scale=true_cfg_scale,
            max_sequence_length=max_sequence_length,
            per_request_images=per_request_images,
            latents=latents,
            attention_kwargs=attention_kwargs,
        )
        refresh_cache = getattr(self, "_cache_dit_refresh_for_schedule", None)
        if refresh_cache is not None:
            # The runner can only refresh before forward() resolves the request's
            # effective sigmas. Size the context from the schedule diffuse() uses.
            refresh_cache(self, ctx["timesteps"], None)
        # Cache-DiT distinguishes CFG branches by transformer-forward parity.  Unlike
        # the other diffusion pipelines this one learns the CFG mode per request, so
        # update the installed cache context before the denoise loop starts.
        set_separate_cfg(self.transformer, ctx["do_true_cfg"])

        latents = self.diffuse(
            ctx["prompt_embeds"],
            ctx["prompt_embeds_mask"],
            ctx["negative_prompt_embeds"],
            ctx["negative_prompt_embeds_mask"],
            ctx["img_mask"],
            ctx["negative_img_mask"],
            ctx["latents"],
            ctx["image_latents"],
            ctx["img_shapes"],
            ctx["timesteps"],
            ctx["do_true_cfg"],
            true_cfg_scale,
            attention_kwargs=self.attention_kwargs,
            additional_transformer_kwargs={
                "return_dict": False,
            },
        )

        self._current_timestep = None

        result = self._decode_latents(latents, height, width, output_type)
        return split_diffusion_output_by_request(
            result,
            req,
            num_outputs_per_prompt=num_images_per_prompt,
        )

    # ── Step-execution protocol ──

    def prepare_encode(
        self,
        state: "StepRequestState",
        **kwargs: Any,
    ) -> "StepRequestState":
        """Populate *state* with encoded prompts, latents, timesteps, and CFG config."""
        sampling = state.sampling
        prompt, negative_prompt = self._extract_prompts([state.prompt] if state.prompt is not None else [])
        per_request_images = self._extract_request_images([state.prompt] if state.prompt is not None else [])

        height = sampling.height or OUTPUT_RESOLUTION
        width = sampling.width or OUTPUT_RESOLUTION
        height, width = normalize_min_aligned_size(height, width, self.vae_scale_factor * 2)
        num_images_per_prompt = sampling.num_outputs_per_prompt if sampling.num_outputs_per_prompt > 0 else 1

        ctx = self._prepare_generation_context(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=sampling.num_inference_steps or DEFAULT_NUM_INFERENCE_STEPS,
            sigmas=sampling.sigmas,
            num_images_per_prompt=num_images_per_prompt,
            generator=sampling.generator,
            true_cfg_scale=sampling.true_cfg_scale if sampling.true_cfg_scale is not None else 1.0,
            max_sequence_length=sampling.max_sequence_length or self._max_length,
            per_request_images=per_request_images,
            attention_kwargs=kwargs.get("attention_kwargs"),
        )

        # prepare_timesteps() has already materialized request-specific timestep
        # state on self.scheduler, so deepcopy preserves dynamic-shifting state
        # without replaying set_timesteps() on the per-request scheduler.
        # Per-request scheduler (must not share state with self.scheduler)
        req_scheduler = copy.deepcopy(self.scheduler)
        req_scheduler.set_begin_index(0)

        state.prompt_embeds = ctx["prompt_embeds"]
        state.prompt_embeds_mask = ctx["prompt_embeds_mask"]
        state.negative_prompt_embeds = ctx["negative_prompt_embeds"]
        state.negative_prompt_embeds_mask = ctx["negative_prompt_embeds_mask"]
        state.latents = ctx["latents"]
        state.timesteps = ctx["timesteps"]
        state.step_index = 0
        state.scheduler = req_scheduler
        state.do_true_cfg = ctx["do_true_cfg"]
        state.guidance = None
        state.img_shapes = ctx["img_shapes"]
        # 2.1 applies plain CFG (no output normalization, unlike 2.0).
        state.sampling.cfg_normalize = False

        # Pipeline-specific state: the image-slot mask is stored *before* the
        # target slots are appended so a step batch can right-pad the prompt
        # region to a common length first. The KV cache is per request —
        # the pipeline is a singleton shared across requests.
        state.extra["image_pad_mask"] = ctx["image_pad_mask"]
        state.extra["negative_image_pad_mask"] = ctx["negative_image_pad_mask"]
        state.extra["image_latents"] = ctx["image_latents"]
        state.extra["height"] = height
        state.extra["width"] = width
        cache_enabled = getattr(self.transformer, "causal_condition", False)
        state.extra["kv_cache"] = (
            QwenImage21KVCache({} for _ in range(self.transformer.num_transformer_blocks)) if cache_enabled else None
        )
        return state

    @staticmethod
    def _kv_cache_phase(kv_cache: list[dict] | None) -> str:
        if kv_cache is None:
            return "none"
        first = kv_cache[0]
        return "decode" if any("key" in branch for branch in first.values()) else "prefill"

    def _release_idle_decode_graphs(self) -> None:
        """Reclaim finished requests' static prefix copies before the next prefill allocates.

        With opt-in persistent retention (cuda_graph_persistent_decode) idle
        entries are kept for re-adoption instead of dropped; only failure
        markers are cleared.
        """
        manager = getattr(self.transformer, "_decode_graph_manager", None)
        if manager is None:
            return
        manager.release_idle_entries()

    def release_step_request(self, state: "StepRequestState") -> None:
        """Drop this request's prefix KV and geometry when the runner retires it.

        The graph table is left alone here. The owner weakref dies with this
        cache; the next prefill drops that dead entry (default) or re-adopts
        it (opt-in persistent retention) before it allocates.
        """
        extra = getattr(state, "extra", None)
        if isinstance(extra, dict):
            extra["kv_cache"] = None
        release_geometry = getattr(self.transformer, "release_request_geometry", None)
        if release_geometry is not None:
            release_geometry()

    @staticmethod
    def _assemble_kv_cache(
        states: list["StepRequestState"],
    ) -> tuple[list[dict] | None, bool]:
        """Merge per-request KV caches for a batched forward.

        Returns `(kv_cache, take_ownership)`. When `take_ownership` is True the
        returned cache is the freshly written prefill cache and its entries must
        be scattered back into the per-request caches by `_scatter_kv_cache`.
        """
        caches = [state.extra.get("kv_cache") for state in states]
        if all(cache is None for cache in caches):
            return None, False
        phases = {QwenImage21Pipeline._kv_cache_phase(cache) for cache in caches}
        if phases == {"prefill"}:
            # Batched prefill: a fresh merged cache collects all requests' prefix
            # K/V; written entries are split back per request after the step.
            num_blocks = len(caches[0])
            return QwenImage21KVCache({} for _ in range(num_blocks)), True
        if phases == {"decode"}:
            if len(caches) == 1:
                # Keep the request owner stable across decode steps. Prefill
                # still scatters and records the padded prefix lengths above.
                return caches[0], False
            # Decode only reads the cache, so a batched view is enough and the
            # per-request caches stay untouched. Merge every stored part — FP8
            # cache entries carry per-request scale tensors alongside "key"/"value".
            # Callers must pass a homogeneous baked-prefix-length group: denoise_step
            # sub-batches by prefill_prompt_seq_len before assembling.
            prefix_lens = {state.extra.get("prefill_prompt_seq_len") for state in states}
            if len(prefix_lens) > 1:
                raise ValueError(
                    "Cannot merge decode KV for requests baked at different padded prompt "
                    "lengths. denoise_step must sub-batch by prefill_prompt_seq_len first."
                )
            num_blocks = len(caches[0])
            merged = QwenImage21KVCache()
            for block_idx in range(num_blocks):
                branches: dict[str, dict[str, torch.Tensor]] = {}
                branch_names = {branch for cache in caches for branch in cache[block_idx]}
                for branch in branch_names:
                    part_names = {part for cache in caches for part in cache[block_idx][branch]}
                    branches[branch] = {
                        part: torch.cat([cache[block_idx][branch][part] for cache in caches], dim=0)
                        for part in sorted(part_names)
                    }
                merged.append(branches)
            return merged, False
        raise ValueError(
            "Cannot batch requests at mixed KV-cache phases (a request starting its first denoise step "
            "joined a batch of in-flight requests). Schedule them separately."
        )

    @staticmethod
    def _decode_group_key(state: "StepRequestState") -> tuple[Any, ...]:
        """Group decode requests by the padded VLM length baked into their KV."""
        return (
            state.extra.get("prefill_prompt_seq_len"),
            state.extra.get("prefill_negative_prompt_seq_len"),
        )

    @staticmethod
    def _split_decode_groups(
        states: list["StepRequestState"],
    ) -> list[list["StepRequestState"]]:
        """Split a decode batch into homogeneous baked-prefix-length groups.

        Preserves first-seen group order and relative order within each group.
        Callers stitch per-group noise preds back into the input request order.
        """
        groups: dict[tuple[Any, ...], list[StepRequestState]] = {}
        order: list[tuple[Any, ...]] = []
        for state in states:
            key = QwenImage21Pipeline._decode_group_key(state)
            if key not in groups:
                order.append(key)
                groups[key] = []
            groups[key].append(state)
        return [groups[key] for key in order]

    @staticmethod
    def _needs_decode_seq_len_split(states: list["StepRequestState"]) -> bool:
        if len(states) <= 1:
            return False
        phases = {QwenImage21Pipeline._kv_cache_phase(state.extra.get("kv_cache")) for state in states}
        if phases != {"decode"}:
            return False
        return len({QwenImage21Pipeline._decode_group_key(state) for state in states}) > 1

    @staticmethod
    def _scatter_kv_cache(
        states: list["StepRequestState"],
        row_counts: list[int],
        kv_cache: list[dict],
    ) -> None:
        """Split a batched prefill cache back into the per-request caches.

        Clone (not ``.contiguous()``) so each request owns independent storage.
        Dim-0 slices of a contiguous merged prefill tensor are already contiguous
        views; keeping those views alive would pin the merged tensor and break
        the ``owner_prefix is not cached_key`` identity check in step-mode
        CUDA-graph decode (every decode would fall back to eager).
        """
        start = 0
        for state, rows in zip(states, row_counts):
            cache = state.extra["kv_cache"]
            for block_idx, block_cache in enumerate(kv_cache):
                for branch, parts in block_cache.items():
                    cache[block_idx][branch] = {
                        part: tensor[start : start + rows].clone() for part, tensor in parts.items()
                    }
            start += rows

    @staticmethod
    def _resolve_prompt_seq_len(
        states: list["StepRequestState"],
        current_seq_len: int,
        extra_key: str = "prefill_prompt_seq_len",
    ) -> int:
        """Prefer the padded VLM length baked into each request's KV at prefill."""
        seq_len = current_seq_len
        for state in states:
            stored = state.extra.get(extra_key)
            if stored is not None:
                seq_len = max(seq_len, int(stored))
        return seq_len

    @staticmethod
    def _pad_rows_to_seq_len(rows: list[torch.Tensor], seq_len: int) -> torch.Tensor:
        padded = []
        for row in rows:
            if row.shape[1] < seq_len:
                row = F.pad(row, (0, seq_len - row.shape[1]), value=False)
            elif row.shape[1] > seq_len:
                row = row[:, :seq_len]
            padded.append(row)
        return torch.cat(padded, dim=0)

    def denoise_step(
        self,
        input_batch: "InputBatch",
        **kwargs: Any,
    ) -> torch.Tensor | None:
        """One denoise step: read from *input_batch*, delegate to CFGParallelMixin.

        Decode batches that mix different baked ``prefill_prompt_seq_len`` values
        (common when the mixed-phase gate forces separate prefills) are
        sub-batched by that length so both requests keep running.
        """
        del kwargs
        if self.interrupt:
            return None

        t = input_batch.timesteps
        self._current_timestep = t
        self.transformer.do_true_cfg = input_batch.do_true_cfg

        states = list(input_batch.states)
        if not states:
            raise ValueError("QwenImage21Pipeline.denoise_step requires per-request states on the InputBatch.")

        if self._needs_decode_seq_len_split(states):
            # Local import: InputBatch is only TYPE_CHECKING at module scope.
            from vllm_omni.diffusion.worker.input_batch import InputBatch as _InputBatch

            preds_by_id: dict[str, torch.Tensor] = {}
            for group in self._split_decode_groups(states):
                group_pred = self._denoise_step_homogeneous(_InputBatch.make_batch(group))
                if group_pred is None:
                    return None
                offset = 0
                for state in group:
                    rows = state.latents.shape[0]
                    preds_by_id[state.request_id] = group_pred[offset : offset + rows]
                    offset += rows
            return torch.cat([preds_by_id[state.request_id] for state in states], dim=0)

        return self._denoise_step_homogeneous(input_batch)

    def _denoise_step_homogeneous(
        self,
        input_batch: "InputBatch",
    ) -> torch.Tensor | None:
        """Run one denoise forward for a KV-compatible state group."""
        if self.interrupt:
            return None

        t = input_batch.timesteps
        self._current_timestep = t
        self.transformer.do_true_cfg = input_batch.do_true_cfg

        states = list(input_batch.states)
        if not states:
            raise ValueError("QwenImage21Pipeline.denoise_step requires per-request states on the InputBatch.")
        # ForwardContext carries one index for this entire transformer forward.
        # Before allowing mixed steps, check every step-dependent consumer:
        # Attention treats an unknown index as a skip with an active skip selector,
        # and W4A8 Linear fallback requires a known index. A representative row's
        # index could select the wrong precision for the other rows.
        step_indices = {state.step_index for state in states}
        if len(step_indices) != 1:
            raise ValueError(f"Qwen-Image-2.1 requires a common denoise step per forward, got {sorted(step_indices)}.")
        step_idx = states[0].step_index

        if self._kv_cache_phase(states[0].extra.get("kv_cache")) == "prefill":
            self._release_idle_decode_graphs()

        latents = input_batch.latents
        timestep = t.expand(latents.shape[0]).to(device=latents.device, dtype=latents.dtype)

        # Assemble the joint image-slot mask: right-pad each request's VLM mask
        # to the batch's padded prompt length, then append the target slots.
        # After a mixed-length prefill, each request's KV prefix stays at that
        # prefill's padded length — keep using it even if later decode batches
        # shrink (longest prompt finished) so mask / RoPE layout still match.
        max_seq_len = self._resolve_prompt_seq_len(states, input_batch.prompt_embeds.shape[1])
        img_mask = self._append_target_slots(
            self._pad_rows_to_seq_len([state.extra["image_pad_mask"] for state in states], max_seq_len),
            latents.shape[1],
        )
        prompt_embeds = input_batch.prompt_embeds
        prompt_embeds_mask = input_batch.prompt_embeds_mask
        if prompt_embeds is not None and prompt_embeds.shape[1] < max_seq_len:
            pad = max_seq_len - prompt_embeds.shape[1]
            prompt_embeds = F.pad(prompt_embeds, (0, 0, 0, pad), value=0.0)
            if prompt_embeds_mask is not None:
                prompt_embeds_mask = F.pad(prompt_embeds_mask, (0, pad), value=False)
        negative_img_mask = None
        negative_prompt_embeds = input_batch.negative_prompt_embeds
        negative_prompt_embeds_mask = input_batch.negative_prompt_embeds_mask
        negative_seq_len = 0
        if input_batch.do_true_cfg:
            negative_seq_len = self._resolve_prompt_seq_len(
                states,
                input_batch.negative_prompt_embeds.shape[1],
                extra_key="prefill_negative_prompt_seq_len",
            )
            negative_img_mask = self._append_target_slots(
                self._pad_rows_to_seq_len(
                    [state.extra["negative_image_pad_mask"] for state in states], negative_seq_len
                ),
                latents.shape[1],
            )
            if negative_prompt_embeds is not None and negative_prompt_embeds.shape[1] < negative_seq_len:
                pad = negative_seq_len - negative_prompt_embeds.shape[1]
                negative_prompt_embeds = F.pad(negative_prompt_embeds, (0, 0, 0, pad), value=0.0)
                if negative_prompt_embeds_mask is not None:
                    negative_prompt_embeds_mask = F.pad(negative_prompt_embeds_mask, (0, pad), value=False)

        image_latents_list = [state.extra["image_latents"] for state in states]
        if all(image_latent is None for image_latent in image_latents_list):
            image_latents = None
        elif all(image_latent is not None for image_latent in image_latents_list):
            image_latents = torch.cat(image_latents_list, dim=0)
        else:
            raise ValueError("Cannot batch a mix of image-conditioned and text-to-image requests in step mode.")

        latent_model_input = latents
        if image_latents is not None:
            latent_model_input = torch.cat([image_latents, latents], dim=1)

        row_counts = [state.latents.shape[0] for state in states]
        kv_cache, take_ownership = self._assemble_kv_cache(states)

        positive_kwargs = {
            "hidden_states": latent_model_input,
            "timestep": timestep / 1000,
            "encoder_hidden_states_mask": prompt_embeds_mask,
            "encoder_hidden_states": prompt_embeds,
            "img_shapes": input_batch.img_shapes,
            "img_mask": img_mask,
            "attention_kwargs": self.attention_kwargs,
            "kv_cache": kv_cache,
            "cache_branch": "cond",
            "return_dict": False,
        }
        if input_batch.do_true_cfg:
            negative_kwargs = {
                "hidden_states": latent_model_input,
                "timestep": timestep / 1000,
                "encoder_hidden_states_mask": negative_prompt_embeds_mask,
                "encoder_hidden_states": negative_prompt_embeds,
                "img_shapes": input_batch.img_shapes,
                "img_mask": negative_img_mask,
                "attention_kwargs": self.attention_kwargs,
                "kv_cache": kv_cache,
                "cache_branch": "uncond",
                "return_dict": False,
            }
        else:
            negative_kwargs = None

        forward_context = get_forward_context() if is_forward_context_available() else None
        previous_step = forward_context.denoise_step_idx if forward_context is not None else None
        try:
            set_forward_context_denoise_step_idx(step_idx)
            noise_pred = self.predict_noise_maybe_with_cfg(
                input_batch.do_true_cfg,
                input_batch.true_cfg_scale,
                positive_kwargs,
                negative_kwargs,
                input_batch.cfg_normalize,
                output_slice=latents.size(1),
            )
        finally:
            if forward_context is not None:
                # Do not reactivate paged KV (or mask an error) while restoring.
                forward_context.denoise_step_idx = previous_step

        if take_ownership:
            # Remember the padded VLM length baked into the per-request KV so a
            # later smaller decode batch can rebuild matching masks.
            for state in states:
                state.extra["prefill_prompt_seq_len"] = max_seq_len
                if input_batch.do_true_cfg:
                    state.extra["prefill_negative_prompt_seq_len"] = negative_seq_len
            self._scatter_kv_cache(states, row_counts, kv_cache)

        return noise_pred

    def step_scheduler(
        self,
        state: "StepRequestState",
        noise_pred: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        """One scheduler step: update ``state.latents`` and advance ``step_index``."""
        if self.interrupt:
            return

        t = state.current_timestep
        state.latents = self.scheduler_step_maybe_with_cfg(
            noise_pred,
            t,
            state.latents,
            state.do_true_cfg,
            per_request_scheduler=state.scheduler,
        )

        state.step_index += 1

    def post_decode(
        self,
        state: "StepRequestState",
        **kwargs: Any,
    ) -> DiffusionOutput:
        """Decode final latents from *state*."""
        self._current_timestep = None

        height = state.extra.get("height") or state.sampling.height or OUTPUT_RESOLUTION
        width = state.extra.get("width") or state.sampling.width or OUTPUT_RESOLUTION
        output_type = kwargs.get("output_type") or state.sampling.output_type or "pil"

        return self._decode_latents(state.latents, height, width, output_type)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
