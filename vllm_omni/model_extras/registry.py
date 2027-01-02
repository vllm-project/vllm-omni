# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from PIL import Image

from vllm_omni.diffusion.interaction.proxy import ProxyStreamSpec
from vllm_omni.model_executor.stage_input_processors.glm_image import (
    compute_max_tokens as glm_image_ar_max_tokens,
)
from vllm_omni.model_extras.bagel import (
    BAGEL_EXTRA_BODY_PARAMS,
    BAGEL_EXTRA_OUTPUT_PARAMS,
    BAGEL_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
)
from vllm_omni.model_extras.bagel import (
    build_image_to_image_prompt as build_bagel_image_to_image_prompt,
)
from vllm_omni.model_extras.bagel import (
    build_text_to_image_prompt as build_bagel_text_to_image_prompt,
)
from vllm_omni.model_extras.bagel import build_x_to_text_prompt as build_bagel_x_to_text_prompt
from vllm_omni.model_extras.cosmos3 import (
    COSMOS3_EXTRA_BODY_PARAMS,
    COSMOS3_EXTRA_OUTPUT_PARAMS,
    COSMOS3_MULTIVIEW_EXTRA_BODY_PARAMS,
)
from vllm_omni.model_extras.cosmos3_nano_sim_auto import (
    COSMOS3_NANO_SIM_AUTO_EXTRA_BODY_PARAMS,
    COSMOS3_NANO_SIM_AUTO_EXTRA_OUTPUT_PARAMS,
)
from vllm_omni.model_extras.cosmos3_nano_sim_bimanual import (
    COSMOS3_NANO_SIM_BIMANUAL_EXTRA_BODY_PARAMS,
    COSMOS3_NANO_SIM_BIMANUAL_EXTRA_OUTPUT_PARAMS,
)
from vllm_omni.model_extras.cosmos3_nano_sim_transfer import (
    COSMOS3_NANO_SIM_TRANSFER_EXTRA_BODY_PARAMS,
    COSMOS3_NANO_SIM_TRANSFER_EXTRA_OUTPUT_PARAMS,
)
from vllm_omni.model_extras.helios import (
    HELIOS_EXTRA_BODY_PARAMS,
    HELIOS_EXTRA_OUTPUT_PARAMS,
)
from vllm_omni.model_extras.hunyuan_image3 import (
    HUNYUAN_IMAGE3_EXTRA_BODY_PARAMS,
    HUNYUAN_IMAGE3_EXTRA_OUTPUT_PARAMS,
    HUNYUAN_IMAGE3_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
)
from vllm_omni.model_extras.hunyuan_image3 import (
    build_ar_stage_inputs as build_hunyuan_image3_ar_stage_inputs,
)
from vllm_omni.model_extras.hunyuan_image3 import build_x_to_text_prompt as build_hunyuan_x_to_text_prompt
from vllm_omni.model_extras.hunyuan_image3 import (
    validate_ar_tokenizer as validate_hunyuan_image3_ar_tokenizer,
)
from vllm_omni.model_extras.hy_nomas import HY_NOMAS_EXTRA_BODY_PARAMS, get_hy_nomas_video_generation_defaults
from vllm_omni.model_extras.invoker_render import invoker_render_proxy_stream_spec
from vllm_omni.model_extras.kandinsky6 import (
    KANDINSKY6_EXTRA_BODY_PARAMS,
    KANDINSKY6_EXTRA_OUTPUT_PARAMS,
    Kandinsky6VideoGenerationDefaults,
    get_kandinsky6_video_generation_defaults,
    preserve_kandinsky6_reference_image_size,
)
from vllm_omni.model_extras.lingbot_video import LINGBOT_VIDEO_EXTRA_BODY_PARAMS
from vllm_omni.model_extras.ltx2 import (
    LTX_EXTRA_BODY_PARAMS,
    LTX_EXTRA_OUTPUT_PARAMS,
    LTX_T2A_EXTRA_BODY_PARAMS,
    ltx_preserves_reference_image_size,
    ltx_transformer_config_subfolder,
)
from vllm_omni.model_extras.magi2 import (
    MAGI2_EXTRA_BODY_PARAMS,
    MAGI2_EXTRA_OUTPUT_PARAMS,
    MAGI2_VIDEO_EXTRA_BODY_PARAMS,
    MAGI2_VIDEO_EXTRA_OUTPUT_PARAMS,
    get_magi2_request_video_generation_defaults,
    get_magi2_video_generation_defaults,
    magi2_preserves_reference_image_size,
)
from vllm_omni.model_extras.mammothmodal2_preview import (
    MAMMOTHMODA2_PREVIEW_EXTRA_BODY_PARAMS,
    MAMMOTHMODA2_PREVIEW_EXTRA_OUTPUT_PARAMS,
    MAMMOTHMODA2_PREVIEW_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
)
from vllm_omni.model_extras.mammothmodal2_preview import (
    build_text_to_image_prompt as build_mammothmoda2_text_to_image_prompt,
)
from vllm_omni.model_extras.mammothmodal2_preview import (
    build_x_to_text_prompt as build_mammothmoda2_x_to_text_prompt,
)
from vllm_omni.model_extras.ming_flash_omni import (
    MING_FLASH_OMNI_EXTRA_BODY_PARAMS,
    MING_FLASH_OMNI_EXTRA_OUTPUT_PARAMS,
    MING_FLASH_OMNI_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
)
from vllm_omni.model_extras.ming_flash_omni import (
    build_image_to_image_prompt as build_ming_flash_omni_image_to_image_prompt,
)
from vllm_omni.model_extras.ming_flash_omni import (
    build_text_to_image_prompt as build_ming_flash_omni_text_to_image_prompt,
)
from vllm_omni.model_extras.ming_image import (
    MING_IMAGE_EXTRA_BODY_PARAMS,
    MING_IMAGE_EXTRA_OUTPUT_PARAMS,
    MING_IMAGE_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
)
from vllm_omni.model_extras.ming_image import (
    build_image_to_image_prompt as build_ming_image_image_to_image_prompt,
)
from vllm_omni.model_extras.ming_image import (
    build_text_to_image_prompt as build_ming_image_text_to_image_prompt,
)
from vllm_omni.model_extras.minimax_h3 import minimax_h3_transformer_subfolder
from vllm_omni.model_extras.pan2 import (
    get_pan2_checkpoint_video_generation_defaults,
    get_pan2_video_generation_defaults,
)
from vllm_omni.model_extras.qwen_image_21 import (
    QWEN_IMAGE_21_EXTRA_BODY_PARAMS,
)
from vllm_omni.model_extras.qwen_image_21 import (
    build_image_to_image_prompt as build_qwen_image_21_image_to_image_prompt,
)
from vllm_omni.model_extras.sana_video import SANA_VIDEO_EXTRA_BODY_PARAMS
from vllm_omni.model_extras.sensenova_u1 import (
    SENSENOVA_U1_EXTRA_BODY_PARAMS,
    SENSENOVA_U1_EXTRA_OUTPUT_PARAMS,
)
from vllm_omni.model_extras.vace import (
    VACE_EXTRA_BODY_PARAMS,
    VACE_EXTRA_OUTPUT_PARAMS,
)
from vllm_omni.model_extras.vace import (
    build_image_to_video_prompt as build_vace_image_to_video_prompt,
)
from vllm_omni.model_extras.video_generation import VideoGenerationDefaults

TextToImagePromptBuilder = Callable[
    [str, str | None, int | None, int | None],
    dict[str, Any],
]
ImageToImagePromptBuilder = Callable[
    [str, str | None, "Image.Image | list[Image.Image]", int | None, int | None],
    dict[str, Any],
]
ImageToVideoPromptBuilder = Callable[
    [
        str,
        str | None,
        "Mapping[str, Any]",
        int | None,
        int | None,
        int | None,
    ],
    dict[str, Any],
]
XToTextPromptBuilder = Callable[[str, str, bool], tuple[dict[str, Any], list[int] | None]]
OutputTensorRange = Literal["negative_one_to_one", "zero_to_one"]


class ReferenceImageSizeResolver(Protocol):
    def __call__(
        self,
        *,
        model: str | None,
        revision: str | None = None,
    ) -> bool: ...


class TransformerConfigSubfolderResolver(Protocol):
    def __call__(
        self,
        *,
        model: str | None,
        revision: str | None = None,
    ) -> str: ...


class RequestVideoGenerationDefaultsBuilder(Protocol):
    def __call__(
        self,
        extra_body: Mapping[str, Any] | None,
        *,
        request_params: Mapping[str, Any] | None,
    ) -> VideoGenerationDefaults: ...


@dataclass(frozen=True)
class ModelExtraSpec:
    """Typed model-specific request/output option declaration."""

    extra_body_params: frozenset[str] = field(default_factory=frozenset)
    extra_output_params: frozenset[str] = field(default_factory=frozenset)
    init_extra_args_for_non_diffusion_stages: bool = False
    output_tensor_range: OutputTensorRange = "negative_one_to_one"
    text_to_image_prompt_builder: TextToImagePromptBuilder | None = None
    image_to_image_prompt_builder: ImageToImagePromptBuilder | None = None
    image_to_video_prompt_builder: ImageToVideoPromptBuilder | None = None
    reference_image_size_resolver: ReferenceImageSizeResolver | None = None
    transformer_config_subfolder_resolver: TransformerConfigSubfolderResolver | None = None
    proxy_stream_spec_resolver: Callable[[str], ProxyStreamSpec] | None = None
    video_generation_defaults_builder: (
        Callable[[Mapping[str, Any] | None], VideoGenerationDefaults | Kandinsky6VideoGenerationDefaults] | None
    ) = None
    request_video_generation_defaults_builder: RequestVideoGenerationDefaultsBuilder | None = None
    checkpoint_video_generation_defaults_builder: (
        Callable[[Mapping[str, Any] | None, str, str | None], VideoGenerationDefaults] | None
    ) = None
    ar_input_builder: Callable[..., Any] | None = None
    ar_tokenizer_validator: Callable[[Any], None] | None = None
    ar_max_tokens_builder: Callable[..., int] | None = None


def default_x_to_text_prompt(
    model: str,
    prompt: str,
    has_image: bool,
) -> tuple[dict[str, Any], list[int] | None]:
    del model, has_image
    return {"prompt": prompt, "modalities": ["text"]}, None


_X_TO_TEXT_SPECS: dict[str, XToTextPromptBuilder] = {
    "bagel": build_bagel_x_to_text_prompt,
    "hunyuan_image3": build_hunyuan_x_to_text_prompt,
    "mammoth_moda2": build_mammothmoda2_x_to_text_prompt,
}


def get_x_to_text_model_family(model: str) -> str:
    """Resolve a text-output prompt family from a checkpoint's config.json."""
    from vllm.transformers_utils.config import get_hf_file_to_dict

    config = get_hf_file_to_dict("config.json", model) or {}
    model_type = str(config.get("model_type", "")).lower()
    architectures = {str(value).lower() for value in (config.get("architectures") or [])}
    if model_type == "bagel" or "bagelforconditionalgeneration" in architectures:
        return "bagel"
    if model_type == "hunyuan_image_3_moe" or any("hunyuanimage3" in value for value in architectures):
        return "hunyuan_image3"
    if "mammoth" in model_type or any("mammothmoda2" in value for value in architectures):
        return "mammoth_moda2"
    return "generic"


def build_x_to_text_prompt(
    model_family: str,
    model: str,
    prompt: str,
    has_image: bool,
) -> tuple[dict[str, Any], list[int] | None]:
    """Build a model-aware T2T/I2T prompt and optional stop-token ids."""
    builder = _X_TO_TEXT_SPECS.get(model_family, default_x_to_text_prompt)
    return builder(model, prompt, has_image)


def default_image_to_image_prompt(
    prompt: str,
    negative_prompt: str | None,
    input_image: Image.Image | list[Image.Image],
    height: int | None = None,
    width: int | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "prompt": prompt,
        "multi_modal_data": {"image": input_image},
    }
    if negative_prompt is not None:
        result["negative_prompt"] = negative_prompt
    return result


def _always_preserve_reference_image_size(
    *,
    model: str | None,
    revision: str | None = None,
) -> bool:
    """Declare that a pipeline owns reference-image geometry."""
    del model, revision
    return True


_EXTRA_SPECS: dict[str, ModelExtraSpec] = {
    "BagelPipeline": ModelExtraSpec(
        extra_body_params=BAGEL_EXTRA_BODY_PARAMS,
        extra_output_params=BAGEL_EXTRA_OUTPUT_PARAMS,
        init_extra_args_for_non_diffusion_stages=BAGEL_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
        text_to_image_prompt_builder=build_bagel_text_to_image_prompt,
        image_to_image_prompt_builder=build_bagel_image_to_image_prompt,
    ),
    "SenseNovaU1Pipeline": ModelExtraSpec(
        extra_body_params=SENSENOVA_U1_EXTRA_BODY_PARAMS,
        extra_output_params=SENSENOVA_U1_EXTRA_OUTPUT_PARAMS,
    ),
    # Cosmos3 scales and center crops the conditioning image to the requested
    # size itself.
    "Cosmos3OmniDiffusersPipeline": ModelExtraSpec(
        extra_body_params=COSMOS3_EXTRA_BODY_PARAMS,
        extra_output_params=COSMOS3_EXTRA_OUTPUT_PARAMS,
        reference_image_size_resolver=_always_preserve_reference_image_size,
        # The shared T2I example already supplies modalities=["image"].
    ),
    "Cosmos3OmniPipeline": ModelExtraSpec(
        extra_body_params=COSMOS3_EXTRA_BODY_PARAMS,
        extra_output_params=COSMOS3_EXTRA_OUTPUT_PARAMS,
        reference_image_size_resolver=_always_preserve_reference_image_size,
    ),
    "Cosmos3MultiviewPipeline": ModelExtraSpec(
        extra_body_params=COSMOS3_MULTIVIEW_EXTRA_BODY_PARAMS,
        extra_output_params=frozenset(),
    ),
    "Cosmos3NanoSimBimanualPipeline": ModelExtraSpec(
        extra_body_params=COSMOS3_NANO_SIM_BIMANUAL_EXTRA_BODY_PARAMS,
        extra_output_params=COSMOS3_NANO_SIM_BIMANUAL_EXTRA_OUTPUT_PARAMS,
    ),
    "Cosmos3NanoSimTransferPipeline": ModelExtraSpec(
        extra_body_params=COSMOS3_NANO_SIM_TRANSFER_EXTRA_BODY_PARAMS,
        extra_output_params=COSMOS3_NANO_SIM_TRANSFER_EXTRA_OUTPUT_PARAMS,
    ),
    "Cosmos3NanoSimAutoPipeline": ModelExtraSpec(
        extra_body_params=COSMOS3_NANO_SIM_AUTO_EXTRA_BODY_PARAMS,
        extra_output_params=COSMOS3_NANO_SIM_AUTO_EXTRA_OUTPUT_PARAMS,
    ),
    "Magi2Pipeline": ModelExtraSpec(
        extra_body_params=MAGI2_EXTRA_BODY_PARAMS,
        extra_output_params=MAGI2_EXTRA_OUTPUT_PARAMS,
        video_generation_defaults_builder=get_magi2_video_generation_defaults,
        reference_image_size_resolver=magi2_preserves_reference_image_size,
    ),
    "Magi2VideoPipeline": ModelExtraSpec(
        extra_body_params=MAGI2_VIDEO_EXTRA_BODY_PARAMS,
        extra_output_params=MAGI2_VIDEO_EXTRA_OUTPUT_PARAMS,
        request_video_generation_defaults_builder=get_magi2_request_video_generation_defaults,
        reference_image_size_resolver=magi2_preserves_reference_image_size,
    ),
    "HyNomasPipeline": ModelExtraSpec(
        extra_body_params=HY_NOMAS_EXTRA_BODY_PARAMS,
        video_generation_defaults_builder=get_hy_nomas_video_generation_defaults,
        output_tensor_range="zero_to_one",
    ),
    "HyNomasModularPipeline": ModelExtraSpec(
        extra_body_params=HY_NOMAS_EXTRA_BODY_PARAMS,
        video_generation_defaults_builder=get_hy_nomas_video_generation_defaults,
        output_tensor_range="zero_to_one",
    ),
    "HeliosPipeline": ModelExtraSpec(
        extra_body_params=HELIOS_EXTRA_BODY_PARAMS,
        extra_output_params=HELIOS_EXTRA_OUTPUT_PARAMS,
    ),
    "Kandinsky6TI2VAPipeline": ModelExtraSpec(
        extra_body_params=KANDINSKY6_EXTRA_BODY_PARAMS,
        extra_output_params=KANDINSKY6_EXTRA_OUTPUT_PARAMS,
        video_generation_defaults_builder=get_kandinsky6_video_generation_defaults,
        reference_image_size_resolver=preserve_kandinsky6_reference_image_size,
        # forward() returns uint8 frames already; declared for completeness.
        output_tensor_range="zero_to_one",
    ),
    "InvokerRenderPipeline": ModelExtraSpec(
        reference_image_size_resolver=_always_preserve_reference_image_size,
        proxy_stream_spec_resolver=invoker_render_proxy_stream_spec,
    ),
    "LingBotVideoPipeline": ModelExtraSpec(
        extra_body_params=LINGBOT_VIDEO_EXTRA_BODY_PARAMS,
        output_tensor_range="zero_to_one",
        # Shared T2I/I2V envelopes select the output modality. LingBot's
        # pipeline owns model-specific validation and normalization.
    ),
    **{
        model_class_name: ModelExtraSpec(
            reference_image_size_resolver=_always_preserve_reference_image_size,
            transformer_config_subfolder_resolver=minimax_h3_transformer_subfolder,
        )
        for model_class_name in (
            "MiniMaxH3Pipeline",
            "MiniMaxH3ModularPipeline",
        )
    },
    # TaoMate-R1 resizes each ordered reference to a 2048-pixel short edge itself.
    "TaoMateR1Pipeline": ModelExtraSpec(
        reference_image_size_resolver=_always_preserve_reference_image_size,
    ),
    "RegenerateH3Pipeline": ModelExtraSpec(
        video_generation_defaults_builder=lambda _: VideoGenerationDefaults(
            width=1344,
            height=768,
            num_frames=124,
            num_inference_steps=3,
            fps=24.0,
            flow_shift=12.0,
            dimension_multiple=32,
            output="regenerate-ic.mp4",
            default_negative_prompt=None,
        ),
    ),
    # PAN 2 scales and center crops the first frame to the requested size itself.
    "PAN2ModularPipeline": ModelExtraSpec(
        reference_image_size_resolver=_always_preserve_reference_image_size,
        video_generation_defaults_builder=get_pan2_video_generation_defaults,
        checkpoint_video_generation_defaults_builder=get_pan2_checkpoint_video_generation_defaults,
    ),
    **{
        model_class_name: ModelExtraSpec(
            extra_body_params=LTX_EXTRA_BODY_PARAMS,
            extra_output_params=LTX_EXTRA_OUTPUT_PARAMS,
            reference_image_size_resolver=ltx_preserves_reference_image_size,
            transformer_config_subfolder_resolver=(
                ltx_transformer_config_subfolder
                if model_class_name in ("LTX2Pipeline", "LTX2TwoStagePipeline")
                else None
            ),
        )
        for model_class_name in (
            "LTX2Pipeline",
            "LTX2TwoStagePipeline",
            "LTX2DistilledOneStagePipeline",
            "LTX2DistilledPipeline",
            "LTX2DistilledTwoStagePipeline",
        )
    },
    # HunyuanImage3 keys on the model architecture name that ``get_model_class_name``
    # reports at runtime for its AR+DiT / AR-only / DiT-only deploys
    # (``od_config.model_class_name`` == the diffusion registry arch key). The
    # "HunyuanImage3Pipeline" alias is kept for any path that surfaces the
    # pipeline class name instead.
    "HunyuanImage3ForCausalMM": ModelExtraSpec(
        extra_body_params=HUNYUAN_IMAGE3_EXTRA_BODY_PARAMS,
        extra_output_params=HUNYUAN_IMAGE3_EXTRA_OUTPUT_PARAMS,
        init_extra_args_for_non_diffusion_stages=HUNYUAN_IMAGE3_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
        ar_input_builder=build_hunyuan_image3_ar_stage_inputs,
        ar_tokenizer_validator=validate_hunyuan_image3_ar_tokenizer,
    ),
    "SanaVideoPipeline": ModelExtraSpec(
        extra_body_params=SANA_VIDEO_EXTRA_BODY_PARAMS,
    ),
    "SanaImageToVideoPipeline": ModelExtraSpec(
        extra_body_params=SANA_VIDEO_EXTRA_BODY_PARAMS,
    ),
    "LTX2TextToAudioPipeline": ModelExtraSpec(
        extra_body_params=LTX_T2A_EXTRA_BODY_PARAMS,
        extra_output_params=LTX_EXTRA_OUTPUT_PARAMS,
        transformer_config_subfolder_resolver=ltx_transformer_config_subfolder,
    ),
    "WanVACEPipeline": ModelExtraSpec(
        extra_body_params=VACE_EXTRA_BODY_PARAMS,
        extra_output_params=VACE_EXTRA_OUTPUT_PARAMS,
        image_to_video_prompt_builder=build_vace_image_to_video_prompt,
    ),
    "MammothModa2DiTPipeline": ModelExtraSpec(
        extra_body_params=MAMMOTHMODA2_PREVIEW_EXTRA_BODY_PARAMS,
        extra_output_params=MAMMOTHMODA2_PREVIEW_EXTRA_OUTPUT_PARAMS,
        init_extra_args_for_non_diffusion_stages=MAMMOTHMODA2_PREVIEW_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
        text_to_image_prompt_builder=build_mammothmoda2_text_to_image_prompt,
    ),
    "MingImagePipeline": ModelExtraSpec(
        extra_body_params=MING_FLASH_OMNI_EXTRA_BODY_PARAMS,
        extra_output_params=MING_FLASH_OMNI_EXTRA_OUTPUT_PARAMS,
        init_extra_args_for_non_diffusion_stages=MING_FLASH_OMNI_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
        text_to_image_prompt_builder=build_ming_flash_omni_text_to_image_prompt,
        image_to_image_prompt_builder=build_ming_flash_omni_image_to_image_prompt,
    ),
    "MingImageDiffusionPipeline": ModelExtraSpec(
        extra_body_params=MING_IMAGE_EXTRA_BODY_PARAMS,
        extra_output_params=MING_IMAGE_EXTRA_OUTPUT_PARAMS,
        init_extra_args_for_non_diffusion_stages=MING_IMAGE_INIT_EXTRA_ARGS_FOR_NON_DIFFUSION_STAGES,
        text_to_image_prompt_builder=build_ming_image_text_to_image_prompt,
        image_to_image_prompt_builder=build_ming_image_image_to_image_prompt,
    ),
    "QwenImage21Pipeline": ModelExtraSpec(
        extra_body_params=QWEN_IMAGE_21_EXTRA_BODY_PARAMS,
        image_to_image_prompt_builder=build_qwen_image_21_image_to_image_prompt,
    ),
    "Flux3Pipeline": ModelExtraSpec(
        extra_body_params=frozenset({"flow_shift"}),
        image_to_image_prompt_builder=default_image_to_image_prompt,
        reference_image_size_resolver=_always_preserve_reference_image_size,
    ),
    # GLM-Image keys on the diffusion pipeline class name that od_config (or
    # the image-output stage fallback) reports; the AR wrapper architecture
    # name is aliased below for AR-only deploys.
    "GlmImagePipeline": ModelExtraSpec(
        # AR generation budget: preview + target + 1 tokens (i2i: target + 1),
        # the count the reference implementation truncates at. ar2diffusion
        # slices the same counts, and grid_token_layout keeps the budget, the
        # parser, and the model's processor and M-RoPE grids in sync. Serving
        # caps each request with this builder so AR generation stops at the
        # reference's truncation budget instead of the deploy-YAML ceiling.
        ar_max_tokens_builder=glm_image_ar_max_tokens,
    ),
}
_EXTRA_SPECS["HeliosPyramidPipeline"] = _EXTRA_SPECS["HeliosPipeline"]
_EXTRA_SPECS["MingImageLayeredDiffusionPipeline"] = _EXTRA_SPECS["MingImageDiffusionPipeline"]

# Alias: some code paths surface HunyuanImage3's pipeline class name rather than
# the architecture name; point both at the same spec.
_EXTRA_SPECS["HunyuanImage3Pipeline"] = _EXTRA_SPECS["HunyuanImage3ForCausalMM"]

# Multi-stage discovery reports the top-level wrapper rather than its DiT
# submodule, so both names must resolve to the same request builders.
_EXTRA_SPECS["MammothModa2ForConditionalGeneration"] = _EXTRA_SPECS["MammothModa2DiTPipeline"]
_EXTRA_SPECS["Mammothmoda2Model"] = _EXTRA_SPECS["MammothModa2DiTPipeline"]

# GLM-Image AR-only deploys surface the wrapper architecture name instead of
# the diffusion pipeline class; point both at the same spec.
_EXTRA_SPECS["GlmImageForConditionalGeneration"] = _EXTRA_SPECS["GlmImagePipeline"]


def _get_spec(model_class_name: str | None) -> ModelExtraSpec | None:
    if not model_class_name:
        return None
    return _EXTRA_SPECS.get(model_class_name)


def get_model_class_name(omni: Any) -> str | None:
    """Extract model_class_name from an Omni/AsyncOmni instance.

    This hides the internal ODConfig plumbing from example scripts.
    """
    engine = getattr(omni, "engine", None)
    if engine is None:
        return None
    od_config = getattr(engine, "od_config", None)
    if od_config is None and hasattr(engine, "get_diffusion_od_config"):
        od_config = engine.get_diffusion_od_config()
    return getattr(od_config, "model_class_name", None) if od_config else None


def get_extra_body_params(model_class_name: str | None) -> frozenset[str]:
    spec = _get_spec(model_class_name)
    return spec.extra_body_params if spec is not None else frozenset()


def get_extra_output_params(model_class_name: str | None) -> frozenset[str]:
    spec = _get_spec(model_class_name)
    return spec.extra_output_params if spec is not None else frozenset()


def has_request_video_generation_defaults(model_class_name: str | None) -> bool:
    """Whether explicit video request fields participate in resolving the model's output grid."""
    spec = _get_spec(model_class_name)
    return spec is not None and spec.request_video_generation_defaults_builder is not None


def get_video_generation_defaults(
    model_class_name: str | None,
    extra_body: Mapping[str, Any] | None = None,
    model: str | None = None,
    revision: str | None = None,
    *,
    request_params: Mapping[str, Any] | None = None,
) -> VideoGenerationDefaults | Kandinsky6VideoGenerationDefaults | None:
    """Return model-owned defaults for the shared video examples, if declared.

    Given the served ``model`` (and ``revision``), a pipeline class whose checkpoints differ in their defaults
    declares a ``checkpoint_video_generation_defaults_builder`` that reads them from the checkpoint.
    Request-aware models may also resolve explicit output fields against their own size and time grids.
    """
    spec = _get_spec(model_class_name)
    if spec is None:
        return None
    request_builder = spec.request_video_generation_defaults_builder
    if request_builder is not None:
        return request_builder(extra_body, request_params=request_params)
    checkpoint_builder = spec.checkpoint_video_generation_defaults_builder
    if checkpoint_builder is not None and model is not None:
        return checkpoint_builder(extra_body, model, revision)
    builder = spec.video_generation_defaults_builder
    return builder(extra_body) if builder is not None else None


def get_output_tensor_range(model_class_name: str | None) -> OutputTensorRange:
    """Return the declared range for floating-point tensor outputs.

    The default preserves the shared examples' historical handling. Pipelines
    that already return normalized tensors declare ``zero_to_one`` explicitly.
    """
    spec = _get_spec(model_class_name)
    if spec is None:
        return "negative_one_to_one"
    return spec.output_tensor_range


def get_transformer_config_subfolder(
    model_class_name: str | None,
    *,
    model: str | None,
    revision: str | None = None,
) -> str:
    """Return the model-declared DiT config subfolder, or the standard default."""
    spec = _get_spec(model_class_name)
    resolver = spec.transformer_config_subfolder_resolver if spec else None
    return resolver(model=model, revision=revision) if resolver else "transformer"


def get_proxy_stream_spec_resolver(model_class_name: str | None) -> Callable[[str], ProxyStreamSpec] | None:
    spec = _get_spec(model_class_name)
    return spec.proxy_stream_spec_resolver if spec else None


def should_preserve_reference_image_size(
    model_class_name: str | None,
    *,
    model: str | None,
    revision: str | None = None,
) -> bool:
    """Return whether the selected pipeline owns reference-image resizing."""
    if model_class_name is None and model is not None:
        from vllm_omni.diffusion.data import resolve_model_class_name

        model_class_name = resolve_model_class_name(model, revision=revision)
    spec = _get_spec(model_class_name)
    resolver = spec.reference_image_size_resolver if spec else None
    return bool(resolver and resolver(model=model, revision=revision))


def should_init_extra_args_for_non_diffusion_stages(model_class_name: str | None) -> bool:
    spec = _get_spec(model_class_name)
    return bool(spec and spec.init_extra_args_for_non_diffusion_stages)


def get_ar_input_builder(model_class_name: str | None) -> Callable[..., Any] | None:
    """Return a model's AR-stage input builder, or ``None`` if undeclared.

    Models with a text/AR stage that needs template-formatted prompt tokens
    and AR stop tokens (e.g. HunyuanImage3) declare an ``ar_input_builder``.
    The shared task examples call it generically when present, so the example
    scripts stay model-agnostic; models without one are unaffected.
    """
    spec = _get_spec(model_class_name)
    return spec.ar_input_builder if spec is not None else None


def get_ar_tokenizer_validator(model_class_name: str | None) -> Callable[[Any], None] | None:
    """Return a model's AR-tokenizer validator, or ``None`` if undeclared.

    Models whose AR prompt/stop-token logic depends on hardcoded special
    token ids (e.g. HunyuanImage3) declare an ``ar_tokenizer_validator`` to
    check those ids against whatever tokenizer actually loads at runtime.
    The shared task examples call it generically, right after loading a real
    tokenizer, so model/tokenizer revision drift fails loudly instead of
    silently producing a request with the wrong stop tokens.
    """
    spec = _get_spec(model_class_name)
    return spec.ar_tokenizer_validator if spec is not None else None


def get_ar_max_tokens_builder(model_class_name: str | None) -> Callable[..., int] | None:
    """Return a model's per-request AR ``max_tokens`` budget builder, if declared.

    Models whose AR stage must emit a size-dependent token count declare an
    ``ar_max_tokens_builder``. GLM-Image's is preview + target + 1 tokens
    (image-to-image: target + 1), the exact count the reference
    implementation truncates at; serving calls it with the request's target
    height/width and the builder resolves an absent size to its model's
    default target grid itself. Models without one keep their configured
    default.
    """
    spec = _get_spec(model_class_name)
    return spec.ar_max_tokens_builder if spec is not None else None


def build_text_to_image_prompt(
    model_class_name: str | None,
    prompt: dict[str, Any],
    height: int | None = None,
    width: int | None = None,
) -> dict[str, Any]:
    """Build a model-specific T2I prompt from an example-owned envelope."""
    spec = _get_spec(model_class_name)
    builder = spec.text_to_image_prompt_builder if spec else None
    if builder is None:
        return prompt
    return builder(
        str(prompt["prompt"]),
        prompt.get("negative_prompt"),
        height,
        width,
    )


def build_image_to_image_prompt(
    model_class_name: str | None,
    prompt: str,
    negative_prompt: str | None,
    input_image: Image.Image | list[Image.Image],
    height: int | None = None,
    width: int | None = None,
) -> dict[str, Any]:
    spec = _get_spec(model_class_name)
    builder: ImageToImagePromptBuilder = default_image_to_image_prompt
    if spec is not None and spec.image_to_image_prompt_builder is not None:
        builder = spec.image_to_image_prompt_builder
    return builder(prompt, negative_prompt, input_image, height, width)


def build_image_to_video_prompt(
    model_class_name: str | None,
    prompt: dict[str, Any],
    height: int | None = None,
    width: int | None = None,
    num_frames: int | None = None,
) -> dict[str, Any]:
    """Build a model-specific I2V prompt from an example-owned envelope."""
    spec = _get_spec(model_class_name)
    builder = spec.image_to_video_prompt_builder if spec else None
    if builder is None:
        return prompt
    media_inputs = prompt.get("multi_modal_data") or {}
    if not isinstance(media_inputs, Mapping):
        raise TypeError("Canonical I2V prompt multi_modal_data must be a mapping.")
    return builder(
        str(prompt["prompt"]),
        prompt.get("negative_prompt"),
        media_inputs,
        height,
        width,
        num_frames,
    )
