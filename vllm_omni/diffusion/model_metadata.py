# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass


@dataclass(frozen=True)
class DiffusionModelMetadata:
    # Keep serving-facing capability metadata in a lightweight shared module so
    # config/model plumbing can read it without importing concrete pipelines.
    supports_multimodal_inputs: bool = False
    max_multimodal_image_inputs: int | None = None
    supports_mixed_reference_inputs: bool = False
    supports_multiview_reference_inputs: bool = False
    # Multipart controls are exposed as ``control_reference`` plus
    # ``control_type`` by the video API.  A pipeline that opts in receives the
    # persisted upload through ``extra_args[control_type]["control_path"]``.
    supported_control_upload_types: tuple[str, ...] = ()
    attention_mask_free: bool = False
    default_attention_backends: tuple[tuple[int | str | None, str], ...] = ()
    final_output_type: str | None = None
    # Additional generation outputs for the default topology (e.g. Cosmos3
    # can return images even though its default output is video).
    additional_output_types: tuple[str, ...] = ()
    # Whether a standalone audio output is served through /v1/audio/generate.
    supports_audio_generation: bool = False
    # Whether ``/v1/videos`` accepts source media plus per-token video/audio
    # noise masks for latent initialization. Unknown pipelines must remain
    # opted out so uploaded files never reach a model that cannot consume them.
    supports_latent_mask_editing: bool = False
    refinement_output_sizes: tuple[str, ...] = ()
    # Whether ``/v1/videos`` accepts the ``timeline_guides`` manifest plus
    # ``guide_files`` uploads, forwarded as ``multi_modal_data["timeline_guides"]``.
    supports_timeline_guides: bool = False
    # Whether the pipeline keeps finished clips' latents under
    # ``extra_args["latent_cache_key"]`` and accepts ``extra_args["continue_from"]``
    # to continue one; the video API tags requests with their job id.
    supports_latent_continuation: bool = False
    # Whether ``/v1/images/segmentations`` may serve this model: it takes one
    # image plus text/box prompts and returns a ``segmentation`` payload.
    supports_segmentation: bool = False
    # Whether ``/v1/videos/segmentations`` may serve this model: it takes one
    # video path plus text prompts and returns a ``video_segmentation`` payload.
    supports_video_segmentation: bool = False
    # Whether ``/v1/videos/depth`` may serve this model: it takes one video path
    # and returns a ``video_depth`` payload of per-frame depth maps.
    supports_video_depth: bool = False
    supports_video_bodies: bool = False
    # Frame rate at which the worker muxes a pre-encoded MP4. When set, the video
    # API's complete-MP4 requests pre-encode on the worker unless they opt out,
    # ask for another frame rate, or enable frame interpolation.
    preencode_mp4_default_fps: float | None = None
    # Leave seconds-to-frames conversion to the pipeline when FPS is omitted.
    uses_model_fps_for_video_duration: bool = False
    native_transformer_config_path: str | None = None
    image_only_references: bool = False

    def default_attention_backend(self, capability_major: int | str | None) -> str | None:
        """This model's default attention backend for a CUDA ``capability_major``, platform name, or ``None``."""
        mapping = dict(self.default_attention_backends)
        if capability_major is not None and capability_major in mapping:
            return mapping[capability_major]
        return mapping.get(None)


# ``extra_args`` keys that only name a request (the video API's job-id tag for
# ``supports_latent_continuation``) and never change its forward schedule, so
# requests differing only in them may share a DLO data-parallel wave.
REQUEST_IDENTITY_EXTRA_ARGS = frozenset({"latent_cache_key"})


# FLUX.2 Klein supports up to four reference images.
FLUX2_KLEIN_MAX_INPUT_IMAGES = 4
QWEN_IMAGE_EDIT_PLUS_MAX_INPUT_IMAGES = 4
# Qwen-Image 2.1 supports up to 10 reference images for image-conditioned generation.
QWEN_IMAGE_21_MAX_INPUT_IMAGES = 10
# Upstream HunyuanImage-3.0 "Multi-Image Fusion" caps reference images at 3.
HUNYUAN_IMAGE3_MAX_INPUT_IMAGES = 3
# Boogu-Image editing (TI2I) supports a single reference image for now.
BOOGU_IMAGE_MAX_INPUT_IMAGES = 1
FLUX3_MAX_INPUT_IMAGES = 10
# SenseNova-U1.5 MoT editing accepts multiple reference images: the pipeline
# expands per-image ``<image>`` placeholders (Image-N prefixes) and folds every
# grid row into the vision embedding / MoT routing. The pipeline splits a global
# 4096x4096 px budget across the references (``max_pixels_per_image =
# min(2048*2048, 4096*4096 // num_images)``) against a per-image upscale floor
# of 512x512, so the cap is the largest count keeping the two reconciled
# (4096*4096 // 512*512 = 64): beyond it the floor would exceed the per-image
# share and the resize upscale branch would blow the documented budget. E2E
# verified with 8/16/32/64 references at 2560x2048; 65 rejected by admission.
SENSENOVA_U1_MAX_INPUT_IMAGES = 64


_DIFFUSION_MODEL_METADATA: dict[str, DiffusionModelMetadata] = {
    "MatrixGame4Pipeline": DiffusionModelMetadata(supports_multimodal_inputs=True, final_output_type="video"),
    "ViduS3Pipeline": DiffusionModelMetadata(
        final_output_type="video",
        default_attention_backends=(("npu", "FLASH_ATTN"), (None, "TORCH_SDPA")),
    ),
    "StableAudioPipeline": DiffusionModelMetadata(final_output_type="audio", supports_audio_generation=True),
    "StableAudio3Pipeline": DiffusionModelMetadata(final_output_type="audio", supports_audio_generation=True),
    "LTX2TextToAudioPipeline": DiffusionModelMetadata(final_output_type="audio", supports_audio_generation=True),
    "DM1FlashPipeline": DiffusionModelMetadata(final_output_type="actions"),
    "Praxis1Pipeline": DiffusionModelMetadata(final_output_type="actions"),
    "HyNomasPipeline": DiffusionModelMetadata(final_output_type="video"),
    "HyNomasModularPipeline": DiffusionModelMetadata(final_output_type="video"),
    "SeedVR2Pipeline": DiffusionModelMetadata(supports_multimodal_inputs=True, final_output_type="video"),
    "Sam3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        supports_segmentation=True,
        supports_video_segmentation=True,
    ),
    "VideoDepthAnythingPipeline": DiffusionModelMetadata(supports_video_depth=True),
    "DepthAnything3Pipeline": DiffusionModelMetadata(supports_video_depth=True),
    "Sam3DBodyPipeline": DiffusionModelMetadata(supports_video_bodies=True),
    "Flux2KleinPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=FLUX2_KLEIN_MAX_INPUT_IMAGES,
    ),
    "QwenImageEditPlusPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=QWEN_IMAGE_EDIT_PLUS_MAX_INPUT_IMAGES,
    ),
    # Qwen-Image 2.1 handles both text-to-image (no image) and
    # image-conditioned requests through the same pipeline class.
    "QwenImage21Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=QWEN_IMAGE_21_MAX_INPUT_IMAGES,
    ),
    "HunyuanImage3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=HUNYUAN_IMAGE3_MAX_INPUT_IMAGES,
    ),
    # Shared by the Base (text-to-image) and Edit (TI2I) checkpoints, which use
    # the same ``BooguImagePipeline`` class. Text-to-image requests simply carry
    # no reference image.
    "BooguImagePipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=BOOGU_IMAGE_MAX_INPUT_IMAGES,
    ),
    "SenseNovaU1Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=SENSENOVA_U1_MAX_INPUT_IMAGES,
    ),
    "MiniMaxH3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=9,
        supports_mixed_reference_inputs=True,
        supported_control_upload_types=("canny", "depth", "hed", "mlsd", "pose", "inpaint"),
        supports_latent_mask_editing=True,
        supports_timeline_guides=True,
        supports_latent_continuation=True,
        preencode_mp4_default_fps=24.0,
        final_output_type="video",
        # H3 represents alignment padding as a second packed sequence.  The
        # packed TRTLLM backend consumes cu_seqlens and isolates that padding.
        attention_mask_free=True,
        default_attention_backends=((10, "FLASHINFER_ATTN"),),
    ),
    "RegenerateH3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=0,
        refinement_output_sizes=("2560x1440", "1920x1080", "3840x2160"),
        final_output_type="video",
        attention_mask_free=True,
    ),
    # The modular alias is served by MiniMaxH3Pipeline and has the same
    # Ref2VA request contract and packed-sequence layout. Every field must stay
    # in sync with it: the repository root ``model_index.json`` declares this
    # alias, so serving the checkpoint by repo id resolves here rather than to
    # ``MiniMaxH3Pipeline``.
    "MiniMaxH3ModularPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=9,
        supports_mixed_reference_inputs=True,
        supported_control_upload_types=("canny", "depth", "hed", "mlsd", "pose", "inpaint"),
        supports_latent_mask_editing=True,
        supports_timeline_guides=True,
        supports_latent_continuation=True,
        preencode_mp4_default_fps=24.0,
        final_output_type="video",
        attention_mask_free=True,
        default_attention_backends=((10, "FLASHINFER_ATTN"),),
    ),
    # MiniMax-H3-Image: t2i without references, edit with ordered references
    # ("Picture i"); it shares H3's packed layout and padding document.
    "MiniMaxH3ImagePipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        # MINIMAX_H3_IMAGE_MAX_REFERENCES in pipeline_minimax_h3_image.py.
        max_multimodal_image_inputs=16,
        final_output_type="image",
        attention_mask_free=True,
    ),
    "PH3ImageModularPipeline": DiffusionModelMetadata(
        final_output_type="image",
        attention_mask_free=True,
    ),
    # TaoMate-H3 is a text-prompted streaming model on the MiniMax-H3 packed
    # layout; alignment padding is a second packed document, as for H3.
    "TaoMateH3Pipeline": DiffusionModelMetadata(
        final_output_type="video",
        attention_mask_free=True,
    ),
    # TaoMate-R1 streams MiniMax-H3 Ref2VA from ordered image references
    # (<Picture i>); MAX_IMAGE_REFERENCES in taomate_r1/conditioning.py.
    "TaoMateR1Pipeline": DiffusionModelMetadata(
        image_only_references=True,
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=9,
        final_output_type="video",
        attention_mask_free=True,
    ),
    "InvokerRenderPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        supports_mixed_reference_inputs=True,
        final_output_type="video",
        attention_mask_free=True,
        native_transformer_config_path="transformer/config.json",
    ),
    "Magi2Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    # The released MAGI-2: a first frame plus ordered image / video / audio
    # references (``ref_N`` in the prompt); MAX_REFERENCE_IMAGES in
    # magi2/references.py, and one more image for the first frame.
    "Magi2VideoPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        supports_latent_mask_editing=True,
        max_multimodal_image_inputs=51,
        supports_mixed_reference_inputs=True,
        final_output_type="video",
    ),
    "KyutaiAuraPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    # Joint text/image-to-video-and-audio, same shape as MiniMaxH3Pipeline
    # above (an MP4 with both tracks) — declared "video" for the same reason:
    # the final container is a video file, so /v1/videos* is the right API
    # surface even though the model also produces audio.
    "Kandinsky6TI2VAPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    "WanPipeline": DiffusionModelMetadata(
        attention_mask_free=True,
        final_output_type="video",
    ),
    "Flux3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=FLUX3_MAX_INPUT_IMAGES,
        final_output_type="image",
    ),
    "WanImageToVideoPipeline": DiffusionModelMetadata(
        attention_mask_free=True,
        final_output_type="video",
    ),
    "WanVACEPipeline": DiffusionModelMetadata(
        attention_mask_free=True,
        final_output_type="video",
    ),
    "WanS2VPipeline": DiffusionModelMetadata(
        attention_mask_free=True,
        final_output_type="video",
    ),
    "CausVidWanPipeline": DiffusionModelMetadata(final_output_type="video"),
    "WanT2VDMD2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "WanI2VDMD2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "LTX2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "LTX2DistilledPipeline": DiffusionModelMetadata(final_output_type="video"),
    "LTX2T2VDMD2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "LTX2I2VDMD2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "HeliosPipeline": DiffusionModelMetadata(final_output_type="video"),
    "HeliosPyramidPipeline": DiffusionModelMetadata(final_output_type="video"),
    "HunyuanVideo15Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "HunyuanVideo15ImageToVideoPipeline": DiffusionModelMetadata(final_output_type="video"),
    # One pipeline serves text-to-video and, with a first frame, image-to-video.
    "PAN2ModularPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    "LingBotVideoPipeline": DiffusionModelMetadata(
        final_output_type="video",
        additional_output_types=("image",),
    ),
    "ABotWorldCausalPipeline": DiffusionModelMetadata(final_output_type="video"),
    # World requires causal multi-frame blocks and does not support Video's T2I mode.
    "LingBotWorldCausalDMDPipeline": DiffusionModelMetadata(final_output_type="video"),
    "LongCatVideoAvatarPipeline": DiffusionModelMetadata(final_output_type="video"),
    "MagiHumanPipeline": DiffusionModelMetadata(final_output_type="video"),
    "DreamIDOmniPipeline": DiffusionModelMetadata(final_output_type="video"),
    "Cosmos3OmniDiffusersPipeline": DiffusionModelMetadata(
        supported_control_upload_types=("edge", "blur", "depth", "seg", "wsm"),
        final_output_type="video",
        additional_output_types=("image",),
    ),
    "Cosmos3OmniPipeline": DiffusionModelMetadata(
        supported_control_upload_types=("edge", "blur", "depth", "seg", "wsm"),
        final_output_type="video",
        additional_output_types=("image",),
    ),
    "Cosmos3MultiviewPipeline": DiffusionModelMetadata(
        supports_multiview_reference_inputs=True,
        final_output_type="video",
    ),
    "Cosmos3NanoSimAutoPipeline": DiffusionModelMetadata(
        supports_multiview_reference_inputs=True,
        uses_model_fps_for_video_duration=True,
        final_output_type="video",
    ),
    "SanaVideoPipeline": DiffusionModelMetadata(final_output_type="video"),
    "SanaImageToVideoPipeline": DiffusionModelMetadata(final_output_type="video"),
    "SanaWmPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    "Cosmos3NanoSimBimanualPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
    ),
}

_DIFFUSION_MODEL_METADATA_ALIASES = {
    "WanDMDPipeline": "WanPipeline",
    "LTX2TwoStagePipeline": "LTX2Pipeline",
    "LTX2DistilledOneStagePipeline": "LTX2DistilledPipeline",
    "LTX2DistilledTwoStagePipeline": "LTX2DistilledPipeline",
    "BooguImageTurboPipeline": "BooguImagePipeline",
}


def get_diffusion_model_metadata(model_class_name: str | None) -> DiffusionModelMetadata:
    # Unknown models fall back to "no special multimodal capabilities" so new
    # pipelines do not accidentally inherit limits meant for other models.
    if model_class_name is None:
        return DiffusionModelMetadata()
    metadata = _DIFFUSION_MODEL_METADATA.get(model_class_name)
    if metadata is not None:
        return metadata
    canonical_name = _DIFFUSION_MODEL_METADATA_ALIASES.get(model_class_name)
    if canonical_name is not None:
        return _DIFFUSION_MODEL_METADATA[canonical_name]
    # Some checkpoints report the HF architecture name diff from internal pipeline class name
    # (e.g. HunyuanImage3ForCausalMM, WanVACEPipeline, OmniVoice ...).
    from vllm_omni.diffusion.registry import _DIFFUSION_MODELS

    entry = _DIFFUSION_MODELS.get(model_class_name)
    if entry is not None:
        # Unpack instead of indexing so a future change to the registry tuple
        # shape fails loudly instead of silently reading the wrong element.
        _, _, pipeline_cls_name = entry
        # Note: the registry ``cls_name`` and the metadata keys are two separate
        # key spaces. Aliases whose pipeline class has no metadata entry (e.g.
        # Wan22VACEPipeline, OmniVoicePipeline) still fall back to the defaults;
        # that is not a regression, it just means no capability override.
        canonical_name = _DIFFUSION_MODEL_METADATA_ALIASES.get(pipeline_cls_name, pipeline_cls_name)
        return _DIFFUSION_MODEL_METADATA.get(canonical_name, DiffusionModelMetadata())
    return DiffusionModelMetadata()
