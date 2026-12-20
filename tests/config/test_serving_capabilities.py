# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model contracts are explicit and owned by deployable pipeline definitions."""

import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerConfig

from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import DeployConfig, StageConfig
from vllm_omni.diffusion.capability_resolvers import MINIMAX_H3_CAPABILITIES, resolve_minimax_h3_capabilities
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.audex.pipeline import (
    AUDEX_THINKER_ONLY_PIPELINE,
    AUDEX_TTA_PIPELINE,
    AUDEX_TTS_PIPELINE,
)
from vllm_omni.model_executor.models.mammoth_moda2.pipeline import MAMMOTH_MODA2_PIPELINE
from vllm_omni.model_executor.models.minimax_h3.continuation_request import (
    CONTINUE_INTO,
    DEFAULT_LATENT_CACHE_CLIPS,
    LATENT_CACHE_CLIPS_CONFIG,
    LATENT_CACHE_DIR_CONFIG,
    resolve_continuation_request,
)
from vllm_omni.model_executor.models.minimax_music3.pipeline import MINIMAX_MUSIC3_PIPELINE
from vllm_omni.request_capabilities import LatentStore
from vllm_omni.serving_capabilities import (
    OPERATIONS,
    TEXT_TO_IMAGE,
    OperationCapability,
    ServingCapabilities,
    declare_capabilities,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
REPO_ROOT = Path(__file__).resolve().parents[2]


def _profile(capabilities, operation, profile_id):
    return next(profile for profile in capabilities.get(operation).profiles if profile.id == profile_id)


def _assert_owned_declaration(capabilities):
    assert capabilities is not None
    assert {operation.id for operation in capabilities.operations} == set(OPERATIONS)
    assert capabilities.sources
    for source in capabilities.sources:
        assert not Path(source).is_absolute()
        assert (REPO_ROOT / source).is_file(), source
    for operation in capabilities.operations:
        assert operation.reason_code
        assert all(profile.reason_code for profile in operation.profiles)


@pytest.mark.parametrize("model_type", sorted(OMNI_PIPELINES))
def test_all_registered_native_entrypoints_declare_contracts(model_type):
    hf_config = Qwen3OmniMoeConfig() if model_type == "qwen3_omni_moe" else None
    if model_type == "qwen3_omni_moe_thinker":
        hf_config = Qwen3OmniMoeThinkerConfig()
    pipeline = resolve_pipeline_config(model_type, hf_config)
    assert pipeline is not None
    _assert_owned_declaration(pipeline.serving_capabilities)


@pytest.mark.parametrize("architecture", sorted(_DIFFUSION_MODELS))
def test_all_diffusion_registry_aliases_reach_a_declaration(architecture):
    _assert_owned_declaration(get_diffusion_model_metadata(architecture).serving_capabilities)


@pytest.mark.parametrize(
    "architecture",
    [
        "VideoDepthAnythingPipeline",
        "DepthAnything3Pipeline",
        "Sam3DBodyPipeline",
        "Motubrain2Pipeline",
        "Alpamayo2EdgePipeline",
    ],
)
def test_estimation_and_robot_outputs_do_not_declare_standard_generation(architecture):
    declaration = get_diffusion_model_metadata(architecture).serving_capabilities
    _assert_owned_declaration(declaration)
    for operation in OPERATIONS:
        assert declaration.get(operation).support == "unsupported"
        assert declaration.get(operation).reason_code == "outside_standard_operations"
    if architecture == "Motubrain2Pipeline":
        assert resolve_pipeline_config("motubrain2").serving_capabilities is declaration
    if architecture == "Alpamayo2EdgePipeline":
        assert resolve_pipeline_config("alpamayo2_edge").serving_capabilities is declaration


@pytest.mark.parametrize(
    "architecture,reason,pipeline",
    [
        ("Cosmos3NanoSimAutoPipeline", "requires_multiview_conditioning", "cosmos3_nano_sim_auto"),
        ("Cosmos3NanoSimTransferPipeline", "requires_control_video", "cosmos3_nano_sim_transfer"),
        ("InvokerRenderPipeline", "requires_frozen_prompt_image_and_proxy", "invoker_render"),
        ("ViduS3Pipeline", "variant_specific_video_inputs", None),
    ],
)
def test_specialized_video_inputs_do_not_advertise_standard_generation(architecture, reason, pipeline):
    declaration = get_diffusion_model_metadata(architecture).serving_capabilities
    _assert_owned_declaration(declaration)
    video = declaration.get("video_generation")
    assert video.support == "unknown"
    assert video.reason_code == reason
    assert all(profile.support == "unknown" for profile in video.profiles)
    assert all(operation.support == "unsupported" for operation in declaration.operations if operation.id != video.id)
    if pipeline is not None:
        assert resolve_pipeline_config(pipeline).serving_capabilities is declaration


def test_minimax_h3_standalone_encoder_only_returns_latents():
    pipeline = resolve_pipeline_config("minimax_h3_s0_only")
    assert [stage.final_output_type for stage in pipeline.stages] == ["latent"]
    for operation in pipeline.serving_capabilities.operations:
        assert operation.support == "unsupported"
        assert operation.reason_code == "outside_standard_operations"
    assert resolve_pipeline_config("minimax_h3_disaggregated").serving_capabilities is MINIMAX_H3_CAPABILITIES


def test_kyutai_aura_requires_both_portrait_and_speech():
    metadata = get_diffusion_model_metadata("KyutaiAuraPipeline")
    declaration = metadata.serving_capabilities
    _assert_owned_declaration(declaration)
    image_to_video = _profile(declaration, "video_generation", "image_to_video")
    assert image_to_video.support == "supported"
    assert image_to_video.required_inputs == ("image", "audio")
    assert image_to_video.outputs == ("video", "audio")
    assert metadata.max_multimodal_image_inputs == 1
    assert _profile(declaration, "video_generation", "text_to_video").support == "unsupported"
    assert _profile(declaration, "video_generation", "video_to_video").support == "unsupported"
    assert declaration.get("speech").support == "unsupported"


@pytest.mark.parametrize("enabled", [False, True])
def test_qwen3_thinker_alias_keeps_checkpoint_audio_selection(tmp_path, enabled):
    (tmp_path / "config.json").write_text(json.dumps({"enable_audio_output": enabled}))
    config = Qwen3OmniMoeThinkerConfig()
    config.name_or_path = str(tmp_path)
    declaration = resolve_pipeline_config("qwen3_omni_moe_thinker", config).serving_capabilities
    assert _profile(declaration, "chat", "text_response").support == "supported"
    assert _profile(declaration, "chat", "audio_response").support == ("supported" if enabled else "unsupported")


def test_confucius_aliases_share_speech_without_assuming_chat_inputs():
    declaration = resolve_pipeline_config("confucius4_tts").serving_capabilities
    assert resolve_pipeline_config("confucius4").serving_capabilities is declaration
    assert _profile(declaration, "speech", "text_to_speech").support == "supported"
    assert _profile(declaration, "chat", "audio_response").support == "unknown"
    assert declaration.get("audio_generation").support == "unsupported"


def test_longcat_audiodit2_shares_its_speech_contract_across_registrations():
    declaration = resolve_pipeline_config("longcat_audiodit").serving_capabilities
    assert get_diffusion_model_metadata("LongCatAudioDiT").serving_capabilities is declaration
    assert get_diffusion_model_metadata("LongCatAudioDiT2Pipeline").serving_capabilities is declaration
    assert _profile(declaration, "speech", "text_to_speech").support == "supported"
    assert _profile(declaration, "chat", "audio_response").support == "unknown"
    assert declaration.get("audio_generation").support == "unsupported"


def test_kimi_audio_keeps_chat_and_read_aloud_contracts_separate():
    declaration = resolve_pipeline_config("kimi_audio").serving_capabilities
    for operation, profile in (("chat", "text_response"), ("chat", "audio_response"), ("speech", "text_to_speech")):
        assert _profile(declaration, operation, profile).support == "supported"
    assert _profile(declaration, "speech", "lyrics_to_music").support == "unsupported"
    assert declaration.get("audio_generation").support == "unsupported"


def test_minicpmo_thinker_only_does_not_inherit_audio_decoder_capabilities():
    thinker = resolve_pipeline_config("minicpmo_4_5_thinker_only").serving_capabilities
    complete = resolve_pipeline_config("minicpmo_4_5").serving_capabilities
    assert _profile(thinker, "chat", "text_response").support == "supported"
    assert _profile(thinker, "chat", "audio_response").support == "unsupported"
    assert _profile(complete, "chat", "audio_response").support == "supported"
    assert thinker.get("speech").support == "unsupported"


@pytest.mark.parametrize(
    ("architecture", "operation", "profile_id", "expected"),
    [
        ("Cosmos3OmniDiffusersPipeline", "image_generation", "text_to_image", "supported"),
        ("Cosmos3OmniDiffusersPipeline", "video_generation", "image_to_video", "supported"),
        ("QwenImagePipeline", "image_edit", "image_to_image", "unsupported"),
        ("QwenImageEditPipeline", "image_generation", "text_to_image", "unsupported"),
        ("QwenImageEditPipeline", "image_edit", "image_to_image", "supported"),
        ("Flux3Pipeline", "chat", "image_response", "supported"),
        ("Flux3Pipeline", "image_generation", "text_to_image", "supported"),
        ("Flux3Pipeline", "image_edit", "image_to_image", "supported"),
        ("WanImageToVideoPipeline", "video_generation", "text_to_video", "unsupported"),
        ("WanImageToVideoPipeline", "video_generation", "image_to_video", "supported"),
        ("WanPipeline", "video_generation", "image_to_video", "unknown"),
        ("PAN2ModularPipeline", "video_generation", "text_to_video", "supported"),
        ("PAN2ModularPipeline", "video_generation", "image_to_video", "supported"),
        ("PAN2ModularPipeline", "video_generation", "video_to_video", "unsupported"),
        ("PAN2ModularPipeline", "image_generation", "text_to_image", "unsupported"),
        ("StableAudioPipeline", "speech", "text_to_speech", "unsupported"),
        ("StableAudioPipeline", "audio_generation", "text_to_audio", "supported"),
        ("GlmImagePipeline", "image_generation", "text_to_image", "unsupported"),
        ("Sam3Pipeline", "image_edit", "image_to_image", "unsupported"),
        ("Praxis1Pipeline", "video_generation", "text_to_video", "unsupported"),
        ("MiniMaxH3ImagePipeline", "chat", "image_response", "unknown"),
        ("MiniMaxH3ImagePipeline", "chat", "text_response", "unsupported"),
        ("MiniMaxH3ImagePipeline", "image_generation", "text_to_image", "unknown"),
        ("MiniMaxH3ImagePipeline", "image_edit", "image_to_image", "unknown"),
        ("DiffusersAdapterPipeline", "image_generation", "text_to_image", "unknown"),
    ],
)
def test_contracts_do_not_follow_default_output_type(architecture, operation, profile_id, expected):
    declaration = get_diffusion_model_metadata(architecture).serving_capabilities
    assert _profile(declaration, operation, profile_id).support == expected


def test_image_and_audio_outputs_do_not_imply_editing_or_tts():
    assert MAMMOTH_MODA2_PIPELINE.serving_capabilities.get("image_edit").support == "unsupported"
    music = MINIMAX_MUSIC3_PIPELINE.serving_capabilities
    assert _profile(music, "speech", "lyrics_to_music").support == "supported"
    assert _profile(music, "speech", "text_to_speech").support == "unsupported"
    tta = AUDEX_TTA_PIPELINE.serving_capabilities
    assert _profile(tta, "speech", "caption_to_audio").support == "supported"
    assert _profile(tta, "speech", "text_to_speech").support == "unsupported"
    assert tta.get("audio_generation").support == "unsupported"


@pytest.mark.parametrize("model_type", ["gradium_phonon_tts", "miso_tts"])
def test_speech_declaration_does_not_assume_chat_prompts(model_type):
    declaration = resolve_pipeline_config(model_type).serving_capabilities
    assert _profile(declaration, "speech", "text_to_speech").support == "supported"
    audio = _profile(declaration, "chat", "audio_response")
    assert audio.support == "unknown"
    assert audio.reason_code == "chat_prompt_contract_undeclared"
    assert _profile(declaration, "chat", "text_response").support == "unsupported"
    for operation in ("image_generation", "image_edit", "video_generation", "audio_generation"):
        assert declaration.get(operation).support == "unsupported"


def test_ace_music_declares_style_conditioned_music_without_read_aloud():
    declaration = resolve_pipeline_config("ace_music_v1_flash").serving_capabilities
    music = _profile(declaration, "speech", "lyrics_to_music")
    assert music.support == "supported"
    assert music.required_inputs == ("instructions",)
    assert music.request.inputs["instructions"].min_count == 1
    assert music.request.inputs["text"].min_count == 0
    assert _profile(declaration, "speech", "text_to_speech").support == "unsupported"
    for profile_id in ("text_response", "audio_response"):
        chat = _profile(declaration, "chat", profile_id)
        assert chat.support == "unknown"
        assert chat.reason_code == "chat_prompt_contract_undeclared"
    assert declaration.get("audio_generation").support == "unsupported"


@pytest.mark.parametrize("model_type", ["chatterbox", "chatterbox_turbo"])
def test_chatterbox_variants_share_speech_without_assuming_chat_prompts(model_type):
    declaration = resolve_pipeline_config(model_type).serving_capabilities
    assert declaration is resolve_pipeline_config("chatterbox_turbo").serving_capabilities
    assert _profile(declaration, "speech", "text_to_speech").support == "supported"
    audio = _profile(declaration, "chat", "audio_response")
    assert audio.support == "unknown"
    assert audio.reason_code == "chat_prompt_contract_undeclared"
    assert _profile(declaration, "chat", "text_response").support == "unsupported"
    for operation in ("image_generation", "image_edit", "video_generation", "audio_generation"):
        assert declaration.get(operation).support == "unsupported"


def test_aura_judged_reuses_the_existing_output_contract():
    declaration = resolve_pipeline_config("aura_omni_judged").serving_capabilities
    assert declaration is resolve_pipeline_config("aura_omni").serving_capabilities
    assert _profile(declaration, "chat", "text_response").support == "supported"
    assert _profile(declaration, "chat", "audio_response").support == "supported"


def test_multiview_declaration_does_not_inherit_standard_video_profiles():
    declaration = get_diffusion_model_metadata("Cosmos3MultiviewPipeline").serving_capabilities
    video = declaration.get("video_generation")
    assert video.support == "unknown"
    assert video.reason_code == "requires_multiview_conditioning"
    assert all(profile.support == "unknown" for profile in video.profiles)
    for operation in set(OPERATIONS) - {"video_generation"}:
        assert declaration.get(operation).support == "unsupported"


def test_declarations_preserve_existing_metadata_overrides_and_defaults():
    assert get_diffusion_model_metadata("LTX2TwoStagePipeline").final_output_type == "video"
    assert get_diffusion_model_metadata("BooguImageTurboPipeline").max_multimodal_image_inputs == 1
    assert get_diffusion_model_metadata("LingBotWorldCausalDMDPipeline").final_output_type == "video"
    assert get_diffusion_model_metadata("Wan22VACEPipeline").final_output_type is None
    assert get_diffusion_model_metadata("CausVidWanPipeline").final_output_type == "video"
    assert get_diffusion_model_metadata("MiniMaxH3ImagePipeline").max_multimodal_image_inputs == 16
    assert get_diffusion_model_metadata("Praxis1Pipeline").final_output_type == "actions"
    assert (
        get_diffusion_model_metadata("Wan22VACEPipeline").serving_capabilities.get("video_generation").support
        == "supported"
    )
    assert (
        resolve_pipeline_config("moss_image").serving_capabilities
        is get_diffusion_model_metadata("MOSSImagePipeline").serving_capabilities
    )


def test_sim_bimanual_does_not_inherit_standard_cosmos_generation():
    declaration = get_diffusion_model_metadata("Cosmos3NanoSimBimanualPipeline").serving_capabilities
    assert resolve_pipeline_config("cosmos3_nano_sim_bimanual").serving_capabilities is declaration
    video = declaration.get("video_generation")
    assert video.support == "unknown"
    assert video.reason_code == "requires_action_conditioning"
    assert all(profile.support == "unknown" for profile in video.profiles)
    assert all(operation.support == "unsupported" for operation in declaration.operations if operation.id != video.id)


def test_selected_pipeline_variant_controls_speech_support():
    assert AUDEX_THINKER_ONLY_PIPELINE.serving_capabilities.get("speech").support == "unsupported"
    assert AUDEX_TTS_PIPELINE.serving_capabilities.get("speech").support == "supported"
    for enabled in (False, True):
        config = Qwen3OmniMoeConfig(enable_audio_output=enabled)
        pipeline = resolve_pipeline_config("qwen3_omni_moe", config)
        declaration = pipeline.serving_capabilities
        expected = "supported" if enabled else "unsupported"
        assert _profile(declaration, "chat", "audio_response").support == expected
        assert declaration.get("speech").support == "unsupported"


@pytest.mark.parametrize("model_type", ["lfm3_omni", "lfm3_audio"])
def test_lfm3_text_deployment_does_not_advertise_the_omitted_codec(model_type):
    full = resolve_pipeline_config(model_type).serving_capabilities
    text = resolve_pipeline_config(f"{model_type}_text").serving_capabilities
    assert full.get("speech").support == "supported"
    assert _profile(full, "chat", "audio_response").support == "unknown"
    assert text.get("speech").support == "unsupported"
    assert _profile(text, "chat", "audio_response").support == "unsupported"
    assert _profile(text, "chat", "text_response").support == "supported"


def test_step_audio2_think_uses_chat_instead_of_standalone_speech():
    think = resolve_pipeline_config("step_audio_2_think").serving_capabilities
    assert _profile(think, "chat", "text_response").support == "supported"
    assert _profile(think, "chat", "audio_response").support == "supported"
    assert think.get("speech").support == "unsupported"
    assert resolve_pipeline_config("step_audio_2").serving_capabilities.get("speech").support == "supported"


def test_fish_thinker_and_turn_detector_do_not_inherit_drama3_speech():
    thinker = resolve_pipeline_config("fish_omni_thinker").serving_capabilities
    assert _profile(thinker, "chat", "text_response").support == "supported"
    assert _profile(thinker, "chat", "audio_response").support == "unsupported"
    assert thinker.get("speech").support == "unsupported"
    assert resolve_pipeline_config("fish_omni").serving_capabilities.get("speech").support == "supported"
    atd = resolve_pipeline_config("fish_atd").serving_capabilities
    assert all(operation.support == "unsupported" for operation in atd.operations)


@pytest.mark.parametrize(
    "model_type",
    [
        "haru",
        "magenta_realtime_3",
        "fish_realtime_duplex",
        "fish_realtime_duplex_drama3",
        "fish_realtime_duplex_qwen3_tts",
    ],
)
def test_realtime_audio_does_not_imply_standard_generation(model_type):
    pipeline = resolve_pipeline_config(model_type)
    assert pipeline.duplex_plugin
    assert pipeline.stages[-1].final_output_type == "audio"
    for operation in pipeline.serving_capabilities.operations:
        assert operation.support == "unsupported"
        assert operation.reason_code == "realtime_session_contract_only"


def test_missing_plugin_declaration_is_unknown_and_partial_stays_partial():
    assert get_diffusion_model_metadata("ThirdPartyPipeline").serving_capabilities is None
    partial = ServingCapabilities((OperationCapability("image_generation", "supported", (TEXT_TO_IMAGE,)),))
    assert partial.get("image_generation").support == "supported"
    assert partial.get("image_edit").support == "unknown"
    assert partial.get("image_edit").reason_code == "declaration_missing"


def test_declaration_rejects_contradictory_ownership():
    with pytest.raises(ValueError, match="belongs to"):
        ServingCapabilities((OperationCapability("chat", "supported", (TEXT_TO_IMAGE,)),))
    with pytest.raises(ValueError, match="Unsupported operation"):
        ServingCapabilities((OperationCapability("image_generation", "unsupported", (TEXT_TO_IMAGE,)),))
    with pytest.raises(ValueError, match="unique IDs"):
        declare_capabilities(TEXT_TO_IMAGE, replace(TEXT_TO_IMAGE), sources=())


@pytest.mark.parametrize(
    "task_type,excluded",
    [
        (None, set()),
        ("auto", set()),
        ("combined", set()),
        ("fl2va", set()),
        ("t2va", set()),
        ("ref2va", {"text_to_video"}),
    ],
)
@pytest.mark.parametrize("config_format", ["legacy", "structured_native", "structured_generic"])
def test_h3_partition_exclusions_do_not_invent_worker_release_tasks(task_type, excluded, config_format):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_PIPELINE

    if config_format == "structured_native":
        stages = VllmOmniConfig.from_pipeline_config(
            MINIMAX_H3_PIPELINE,
            user_deploy_config=DeployConfig(),
            cli_overrides={"model": "local-checkpoint", "task_type": task_type},
        ).stage_configs
    elif config_format == "structured_generic":
        stages = StageConfigFactory.create_typed_default_diffusion(
            "local-checkpoint", {"model_class_name": "MiniMaxH3Pipeline", "task_type": task_type}
        ).stage_configs
    else:
        stages = [StageConfig(0, "diffusion", yaml_engine_args={"task_type": task_type}).to_omegaconf()]
    declaration = resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)
    for profile in declaration.get("video_generation").profiles:
        assert profile.support == ("unsupported" if profile.id in excluded else "unknown")
        assert profile.reason_code == (
            "startup_partition_excludes_profile" if profile.id in excluded else "worker_checkpoint_tasks_unavailable"
        )
        assert profile.outputs == ("video", "audio")
        for role in ("source_video", "video_noise_mask", "audio_noise_mask"):
            constraint = profile.request.inputs[role]
            assert (constraint.support, constraint.min_count, constraint.max_count) == ("supported", 0, 1)
            assert role not in profile.required_inputs


def test_h3_conflicting_stage_tasks_keep_worker_dependent_modes_unknown():
    stages = [{"diffusion_config": {"task_type": task}} for task in ("ref2va", "t2va")]
    declaration = resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)
    assert declaration == MINIMAX_H3_CAPABILITIES
    assert all(profile.support == "unknown" for profile in declaration.get("video_generation").profiles)


def test_h3_native_and_modular_models_share_pipeline_declaration():
    from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_PIPELINE

    for architecture in ("MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline"):
        assert (
            get_diffusion_model_metadata(architecture).serving_capabilities is MINIMAX_H3_PIPELINE.serving_capabilities
        )


def _h3_continuations(declaration):
    return [profile.request.continuation for profile in declaration.get("video_generation").profiles]


def _h3_stages(config_format, options):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_PIPELINE

    if config_format == "structured_native":
        return VllmOmniConfig.from_pipeline_config(
            MINIMAX_H3_PIPELINE,
            user_deploy_config=DeployConfig(),
            cli_overrides={"model": "local-checkpoint", **options},
        ).stage_configs
    if config_format == "structured_generic":
        return StageConfigFactory.create_typed_default_diffusion(
            "local-checkpoint", {"model_class_name": "MiniMaxH3Pipeline", **options}
        ).stage_configs
    return [StageConfig(0, "diffusion", yaml_engine_args=options).to_omegaconf()]


def test_h3_continuation_geometry_describes_the_request_validator():
    from vllm_omni.diffusion.models.minimax_h3.time_request import MINIMAX_H3_SHAPE_PLANNER
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import resolve_minimax_h3_shape

    continuations = _h3_continuations(MINIMAX_H3_CAPABILITIES)
    assert len(continuations) == 3 and all(item == continuations[0] for item in continuations)
    continuation = continuations[0]
    assert continuation.support == "supported"
    grid, fps, overlap = continuation.frame_grid, continuation.fps, continuation.default_overlap_frames
    longest = continuation.max_frames
    assert longest == next(
        frames for frames in itertools.count(grid.offset, grid.step) if frames >= continuation.max_seconds * fps
    )

    def window(num_frames, **extra):
        sampling = OmniDiffusionSamplingParams(
            fps=fps, num_frames=num_frames, height=768, width=1344, extra_args={"aspect_ratio": "16:9", **extra}
        )
        try:
            return resolve_minimax_h3_shape("t2va", sampling, None)[2]
        except OmniClientError:
            return None

    assert {window(frames) for frames in range(2, 2 * longest)} - {None} == {
        frames for frames in range(grid.offset, longest + 1, grid.step) if frames >= continuation.min_seconds * fps
    }
    new = continuation.continue_from_grid
    for frames in range(2, 2 * longest):
        returned = next(n for n in itertools.count(grid.offset, grid.step) if n >= frames) - grid.offset
        assert returned % new.step == new.offset
        legal = frames >= continuation.min_seconds * fps and overlap + returned <= longest
        assert window(frames, continue_from="clip") == (overlap + returned if legal else None)

    accepted = set()
    for frames in range(-2 * grid.step, 4 * grid.step):
        try:
            resolve_continuation_request({"continue_from": "clip", "continue_overlap_frames": frames})
        except OmniClientError:
            continue
        accepted.add(frames)
    assert accepted == set(range(continuation.overlap_grid.offset, 4 * grid.step, continuation.overlap_grid.step))
    assert overlap in accepted
    rate = MINIMAX_H3_SHAPE_PLANNER.audio_latent_t(1.0)
    assert continuation.audio_grid_frames == min(
        frames for frames in range(1, int(fps) + 1) if frames * rate % fps == 0
    )


@pytest.mark.parametrize(
    "clips,capacity,support,continue_into",
    [
        (None, DEFAULT_LATENT_CACHE_CLIPS, "supported", "unknown"),
        (4, 4, "supported", "unknown"),
        (0, 0, "unsupported", "unsupported"),
    ],
)
@pytest.mark.parametrize("config_format", ["legacy", "structured_native", "structured_generic"])
def test_h3_continuation_store_follows_the_resolved_latent_cache_size(
    clips, capacity, support, continue_into, config_format
):
    options: dict[str, object] = {"task_type": "t2va"}
    if clips is not None:
        options["additional_config"] = {LATENT_CACHE_CLIPS_CONFIG: clips}
    stages = _h3_stages(config_format, options)
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert (continuation.support, continuation.continue_into) == (support, continue_into)
        assert continuation.latent_store == LatentStore(capacity=capacity, persistent=False)


@pytest.mark.parametrize("sizes", [(4, 8), (True,), ("64",), (64.0,), (-1,)])
def test_h3_conflicting_or_invalid_latent_cache_sizes_leave_capacity_unknown(sizes):
    stages = [{"diffusion_config": {"additional_config": {LATENT_CACHE_CLIPS_CONFIG: clips}}} for clips in sizes]
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert continuation.support == "supported"
        assert continuation.latent_store == LatentStore(persistent=False)


@pytest.mark.parametrize(
    "config,persistent",
    [
        ({}, False),
        ({LATENT_CACHE_DIR_CONFIG: "/latents"}, True),
        ({LATENT_CACHE_DIR_CONFIG: "/latents", LATENT_CACHE_CLIPS_CONFIG: 0}, False),
        ({LATENT_CACHE_DIR_CONFIG: "latents"}, None),
    ],
)
@pytest.mark.parametrize("config_format", ["legacy", "structured_native", "structured_generic"])
def test_h3_continuation_store_is_persistent_with_a_latent_cache_dir(config_format, config, persistent):
    stages = _h3_stages(config_format, {"task_type": "t2va", "additional_config": config})
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert continuation.latent_store.persistent is persistent


@pytest.mark.parametrize(
    "mode,pin_modes,continue_into",
    [
        ({}, ("none", "video", "all"), "unknown"),
        ({"step_execution": True}, ("none", "video", "all"), "unsupported"),
        ({"kv_isolate": True}, ("none",), "unsupported"),
    ],
)
@pytest.mark.parametrize("config_format", ["legacy", "structured_native", "structured_generic"])
def test_h3_continuation_options_follow_the_execution_mode(config_format, mode, pin_modes, continue_into):
    stages = _h3_stages(config_format, {"task_type": "t2va", **mode})
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert (continuation.pin_modes, continuation.return_overlap, continuation.continue_into) == (
            pin_modes,
            "supported",
            continue_into,
        )


@pytest.mark.parametrize(
    "config_format,options",
    [
        *(
            (config_format, {"lora_path": path})
            for config_format in ("legacy", "structured_native", "structured_generic")
            for path in ("/adapters/h3.safetensors", ["/adapters/h3.safetensors"])
        ),
        ("legacy", {"model_class_name": "MiniMaxH3ModularPipeline"}),
        ("structured_generic", {"model_class_name": "MiniMaxH3ModularPipeline"}),
    ],
)
def test_h3_weights_read_at_load_leave_continue_into_unknown(config_format, options):
    stages = _h3_stages(config_format, {"task_type": "t2va", **options})
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert (continuation.pin_modes, continuation.continue_into) == (("none", "video", "all"), "unknown")
    stages = _h3_stages(config_format, {"task_type": "t2va", "step_execution": True, **options})
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert continuation.continue_into == "unsupported"


def test_h3_fasth3_checkpoint_on_the_split_pipeline_leaves_continue_into_unknown(tmp_path):
    from vllm_omni.model_executor.models.minimax_h3.checkpoint import is_minimax_h3_modular

    for name in ("modular_model_index.json", "fastvideo_inference.json"):
        (tmp_path / name).write_text("{}")
    assert is_minimax_h3_modular(str(tmp_path))
    stages = _h3_stages("structured_native", {"task_type": "t2va", "model": str(tmp_path)})
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert (continuation.pin_modes, continuation.continue_into) == (("none", "video", "all"), "unknown")


@pytest.mark.parametrize(
    "options,continue_into",
    [
        ({"cache_backend": "tea_cache"}, "unsupported"),
        ({"cache_backend": "cache_dit"}, "unknown"),
        ({"lora_path": "/adapters/h3.safetensors", "lora_application": "startup-merge"}, "unsupported"),
        ({"lora_path": "/adapters/h3.safetensors", "lora_application": "startup-merge", "lora_scale": 0.0}, "unknown"),
        ({"lora_path": "/adapters/h3.safetensors", "lora_application": "runtime"}, "unknown"),
    ],
)
@pytest.mark.parametrize("config_format", ["legacy", "structured_native", "structured_generic"])
def test_h3_deployments_that_refuse_timeline_guides_refuse_continue_into(config_format, options, continue_into):
    stages = _h3_stages(config_format, {"task_type": "t2va", **options})
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert (continuation.pin_modes, continuation.continue_into) == (("none", "video", "all"), continue_into)


def test_h3_stages_that_disagree_on_the_cache_backend_leave_continue_into_unknown():
    stages = [{"diffusion_config": {"cache_backend": backend}} for backend in ("none", "tea_cache")]
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert continuation.continue_into == "unknown"


def test_h3_conflicting_execution_modes_leave_the_options_unknown():
    stages = [{"diffusion_config": {"kv_isolate": flag, "step_execution": flag}} for flag in (False, True)]
    for continuation in _h3_continuations(resolve_minimax_h3_capabilities(MINIMAX_H3_CAPABILITIES, stages)):
        assert (continuation.pin_modes, continuation.continue_into) == (None, "unknown")


def test_h3_declared_continuation_options_are_the_ones_the_model_accepts():
    from vllm_omni.diffusion.models.minimax_h3.continuation import (
        resolve_continuation_pin,
        resolve_continue_return_overlap,
    )

    continuation = _h3_continuations(MINIMAX_H3_CAPABILITIES)[0]
    chained = {"continue_from": "clip"}
    for pin in continuation.pin_modes:
        assert resolve_continuation_pin({**chained, "continuation_pin": pin}, continuation=None) == pin
    with pytest.raises(OmniClientError, match="continuation_pin must be one of"):
        resolve_continuation_pin({**chained, "continuation_pin": "audio"}, continuation=None)
    assert continuation.return_overlap == "supported"
    assert resolve_continue_return_overlap({**chained, "continue_return_overlap": True}) is True
    assert continuation.continue_into == "unknown"
    assert resolve_continuation_request({CONTINUE_INTO: "clip"}, CONTINUE_INTO).source == "clip"


def test_cosmos_common_modes_and_worker_only_scheduler_limits():
    declaration = get_diffusion_model_metadata("Cosmos3OmniDiffusersPipeline").serving_capabilities
    assert _profile(declaration, "image_generation", "text_to_image").support == "supported"
    assert _profile(declaration, "video_generation", "image_to_video").support == "supported"
    for profile_id in ("text_to_video", "video_to_video"):
        profile = _profile(declaration, "video_generation", profile_id)
        assert profile.support == "unknown"
        assert profile.reason_code == "worker_scheduler_mode_unavailable"
    assert dict(_profile(declaration, "video_generation", "image_to_video").constraints)["optional_outputs"] == (
        "audio",
    )


@pytest.mark.parametrize(
    "architecture,profile_id",
    [
        ("LTX2Pipeline", "text_to_video"),
        ("LTX2DistilledTwoStagePipeline", "image_to_video"),
        ("WanS2VPipeline", "image_to_video"),
    ],
)
def test_joint_video_audio_outputs_are_not_reduced_to_container_type(architecture, profile_id):
    declaration = get_diffusion_model_metadata(architecture).serving_capabilities
    assert _profile(declaration, "video_generation", profile_id).outputs == ("video", "audio")


def test_startup_refiner_is_optional_serializable_and_uses_resolved_stages():
    from vllm_omni.config.stage_config import PipelineConfig
    from vllm_omni.engine.omni_engine_base import OmniEngineBase
    from vllm_omni.model_executor.models.minimax_h3.pipeline import MINIMAX_H3_PIPELINE

    engine = object.__new__(OmniEngineBase)
    engine.stage_configs = VllmOmniConfig.from_pipeline_config(
        MINIMAX_H3_PIPELINE,
        user_deploy_config=DeployConfig(),
        cli_overrides={"model": "local-checkpoint", "task_type": "ref2va"},
    ).stage_configs
    engine._set_pipeline_runtime_config(MINIMAX_H3_PIPELINE, None)
    assert _profile(engine.serving_capabilities, "video_generation", "text_to_video").support == "unsupported"
    assert _profile(MINIMAX_H3_PIPELINE.serving_capabilities, "video_generation", "text_to_video").support == "unknown"
    assert json.loads(json.dumps(asdict(MINIMAX_H3_PIPELINE)))["serving_capabilities_resolver"]
    plugin = PipelineConfig(model_type="third_party", model_arch="ThirdParty", stages=MINIMAX_H3_PIPELINE.stages)
    engine._set_pipeline_runtime_config(plugin, None)
    assert all(engine.serving_capabilities.get(operation).support == "unknown" for operation in OPERATIONS)


@pytest.mark.parametrize(
    "model,profile_id,inputs",
    [
        ("OpenMOSS-Team/MOSS-TTS", "text_to_speech", ("text",)),
        ("OpenMOSS-Team/MOSS-SoundEffect", "caption_to_audio", ("ambient_sound",)),
        ("OpenMOSS-Team/MOSS-VoiceGenerator", "text_to_speech", ("text", "instructions")),
    ],
)
@pytest.mark.parametrize("config_format", ["legacy", "structured"])
def test_moss_shared_topology_preserves_distinct_speech_contracts(model, profile_id, inputs, config_format):
    from vllm_omni.model_executor.models.moss_tts.pipeline import MOSS_TTS_PIPELINE, resolve_moss_capabilities

    stages = (
        VllmOmniConfig.from_pipeline_config(
            MOSS_TTS_PIPELINE, user_deploy_config=DeployConfig(), cli_overrides={"model": model}
        ).stage_configs
        if config_format == "structured"
        else [StageConfig(0, "moss_tts", yaml_engine_args={"model": model}).to_omegaconf()]
    )
    declaration = resolve_moss_capabilities(MOSS_TTS_PIPELINE.serving_capabilities, stages)
    profile = _profile(declaration, "speech", profile_id)
    assert profile.support == "supported" and profile.required_inputs == inputs
    if profile_id == "caption_to_audio":
        assert _profile(declaration, "speech", "text_to_speech").support == "unsupported"


@pytest.mark.parametrize(
    "model_type",
    ["aura_omni", "joyai_vl_interaction", "joyai_vl_interaction_asr", "ming_flash_omni", "bailing_moe_v3_audio"],
)
def test_downstream_talker_does_not_establish_standalone_speech_contract(model_type):
    declaration = resolve_pipeline_config(model_type).serving_capabilities
    assert declaration.get("speech").support == "unsupported"
    assert _profile(declaration, "chat", "audio_response").support == "supported"
