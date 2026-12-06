# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from functools import partial
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKLWan,
    DPMSolverMultistepScheduler,
    SanaVideoPipeline,
    SanaVideoTransformer3DModel,
)
from transformers import Gemma2Config, Gemma2Model, GemmaTokenizerFast

from tests.diffusion.models.kandinsky_image_sr_omni.tiny_bundle import write_tiny_bundle
from tests.helpers.tiny_model import _get_tiny_model_path, build_tiny_from_configs

TINY_CONFIGS_DIR = Path(__file__).parent / "tiny_configs"


def _shrink_dit_rope_config(
    config: dict,
    num_layers: int = 2,
    num_single_layers: int | None = None,
    target_head_dim: int = 32,
    target_heads: int = 4,
    default_axes_dims_rope: list[int] | None = None,
    joint_attention_dim: int | None = None,
) -> dict:
    config["num_layers"] = num_layers
    if num_single_layers is not None:
        config["num_single_layers"] = num_single_layers
    if joint_attention_dim is not None:
        config["joint_attention_dim"] = joint_attention_dim
    axes_dims_rope = config.get("axes_dims_rope", default_axes_dims_rope)
    factor = config["attention_head_dim"] / target_head_dim
    config["attention_head_dim"] = target_head_dim
    config["num_attention_heads"] = target_heads
    config["axes_dims_rope"] = [int(d / factor) for d in axes_dims_rope]
    return config


def tiny_flux2_klein_builder() -> str:
    """Build a tiny Flux2Klein model from vendored configs."""
    return build_tiny_from_configs(
        "Flux2KleinPipeline", "black-forest-labs/FLUX.2-klein-4B", TINY_CONFIGS_DIR / "Flux2KleinPipeline"
    )


def tiny_ltx2_builder() -> str:
    """Build a tiny LTX2 model from vendored configs."""
    return build_tiny_from_configs("LTX2Pipeline", "Lightricks/LTX-2", TINY_CONFIGS_DIR / "LTX2Pipeline")


def tiny_ltx2_audio_builder() -> str:
    """Build the shared tiny LTX checkpoint used by the audio-only runtime."""
    model_dir = build_tiny_from_configs(
        "LTX2TextToAudioPipeline", "Lightricks/LTX-2", TINY_CONFIGS_DIR / "LTX2Pipeline"
    )
    index_path = Path(model_dir) / "model_index.json"
    index = json.loads(index_path.read_text())
    index["_class_name"] = "LTX2TextToAudioPipeline"
    index_path.write_text(json.dumps(index, indent=2))
    return model_dir


def _build_tiny_sana_video(pipeline_name: str) -> str:
    """Build a tiny 480p SANA-Video model without downloading model weights.

    The tokenizer is the only component loaded from the upstream repository.
    All modules with weights are initialized locally from intentionally small
    configs, and the scheduler is constructed from its weight-free config. The
    I2V pipeline shares this diffusers layout, so it reuses the same components
    and only rewrites model_index.json's ``_class_name`` to its own class.
    """
    model_id = "Efficient-Large-Model/SANA-Video_2B_480p_diffusers"
    model_dir = _get_tiny_model_path(pipeline_name)

    tokenizer = GemmaTokenizerFast.from_pretrained(model_id, subfolder="tokenizer")
    scheduler = DPMSolverMultistepScheduler(
        algorithm_type="dpmsolver++",
        flow_shift=8.0,
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
    )
    text_encoder = Gemma2Model(
        Gemma2Config(
            vocab_size=256000,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
            sliding_window=256,
            layer_types=["sliding_attention"],
        )
    )
    transformer = SanaVideoTransformer3DModel(
        in_channels=16,
        out_channels=16,
        num_attention_heads=2,
        attention_head_dim=16,
        num_layers=2,
        num_cross_attention_heads=2,
        cross_attention_head_dim=16,
        cross_attention_dim=32,
        caption_channels=32,
        mlp_ratio=2.0,
        sample_size=30,
        patch_size=(1, 2, 2),
    )
    vae = AutoencoderKLWan(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=16,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.0] * 16,
        latents_std=[1.0] * 16,
    )
    pipeline = SanaVideoPipeline(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        transformer=transformer,
        scheduler=scheduler,
    )
    pipeline.to(dtype=torch.bfloat16).save_pretrained(model_dir)
    if pipeline_name != "SanaVideoPipeline":
        index_path = Path(model_dir) / "model_index.json"
        index = json.loads(index_path.read_text())
        index["_class_name"] = pipeline_name
        index_path.write_text(json.dumps(index, indent=2))
    return model_dir


def tiny_sana_video_builder() -> str:
    return _build_tiny_sana_video("SanaVideoPipeline")


def tiny_sana_video_i2v_builder() -> str:
    return _build_tiny_sana_video("SanaImageToVideoPipeline")


def _shrink_flux_clip_text_encoder(config: dict) -> dict:
    config["num_hidden_layers"] = 2
    return config


def _shrink_flux_t5_text_encoder(config: dict) -> dict:
    config["num_layers"] = 2
    config["num_decoder_layers"] = 2
    config["d_ff"] = 64
    config["num_heads"] = 4
    return config


def _shrink_qwen_text_encoder_config(config: dict, hidden_size: int = 64) -> dict:
    """Shrink a Qwen2.5-VL text encoder (nested Qwen-Image or flat LongCat layout)."""
    # Nested: text fields live under text_config, with top-level mirrors.
    # Flat: text fields live at the top level.
    text_config = config["text_config"] if "text_config" in config else config
    old_head_dim = text_config["hidden_size"] / text_config["num_attention_heads"]
    text_config["num_hidden_layers"] = 2
    text_config["intermediate_size"] = 64
    text_config["hidden_size"] = hidden_size
    text_config["num_attention_heads"] = 2
    text_config["num_key_value_heads"] = 2
    if "layer_types" in text_config:
        text_config["layer_types"] = text_config["layer_types"][:2]
    factor = old_head_dim / (hidden_size / 2)
    mrope_section = text_config["rope_scaling"]["mrope_section"]
    text_config["rope_scaling"]["mrope_section"] = [round(d / factor) for d in mrope_section]
    config["num_hidden_layers"] = 2
    config["intermediate_size"] = 64
    config["hidden_size"] = hidden_size
    config["num_attention_heads"] = 2
    config["num_key_value_heads"] = 2
    config["vision_config"]["depth"] = 2
    config["vision_config"]["intermediate_size"] = 64
    config["vision_config"]["fullatt_block_indexes"] = [0, 1]
    config["vision_config"]["out_hidden_size"] = hidden_size
    return config


def _shrink_qwen_transformer_config(config: dict, joint_attention_dim: int = 64) -> dict:
    return _shrink_dit_rope_config(config, joint_attention_dim=joint_attention_dim)


def tiny_qwen_image_builder() -> str:
    return build_tiny_from_configs(
        "QwenImagePipeline",
        "Qwen/Qwen-Image",
        transform={"text_encoder": _shrink_qwen_text_encoder_config, "transformer": _shrink_qwen_transformer_config},
    )


def tiny_qwen_image_edit_builder() -> str:
    return build_tiny_from_configs(
        "QwenImageEditPipeline",
        "Qwen/Qwen-Image-Edit",
        transform={"text_encoder": _shrink_qwen_text_encoder_config, "transformer": _shrink_qwen_transformer_config},
    )


def tiny_qwen_image_edit_plus_builder() -> str:
    return build_tiny_from_configs(
        "QwenImageEditPlusPipeline",
        "Qwen/Qwen-Image-Edit-2511",
        transform={"text_encoder": _shrink_qwen_text_encoder_config, "transformer": _shrink_qwen_transformer_config},
    )


def tiny_longcat_image_builder() -> str:
    return build_tiny_from_configs(
        "LongCatImagePipeline",
        "meituan-longcat/LongCat-Image",
        transform={
            "text_encoder": _shrink_qwen_text_encoder_config,
            "transformer": partial(
                _shrink_dit_rope_config,
                num_single_layers=2,
                default_axes_dims_rope=[16, 56, 56],
                joint_attention_dim=64,
            ),
        },
    )


def tiny_longcat_image_edit_builder() -> str:
    return build_tiny_from_configs(
        "LongCatImageEditPipeline",
        "meituan-longcat/LongCat-Image-Edit",
        transform={
            "text_encoder": _shrink_qwen_text_encoder_config,
            "transformer": partial(
                _shrink_dit_rope_config,
                num_single_layers=2,
                default_axes_dims_rope=[16, 56, 56],
                joint_attention_dim=64,
            ),
        },
    )


def tiny_flux_builder() -> str:
    return build_tiny_from_configs(
        "FluxPipeline",
        "black-forest-labs/FLUX.1-schnell",
        transform={
            "text_encoder": _shrink_flux_clip_text_encoder,
            "text_encoder_2": _shrink_flux_t5_text_encoder,
            "transformer": partial(_shrink_dit_rope_config, num_single_layers=2, default_axes_dims_rope=[16, 56, 56]),
        },
    )


def tiny_flux_kontext_builder() -> str:
    return build_tiny_from_configs(
        "FluxKontextPipeline",
        "black-forest-labs/FLUX.1-Kontext-dev",
        transform={
            "text_encoder": _shrink_flux_clip_text_encoder,
            "text_encoder_2": _shrink_flux_t5_text_encoder,
            "transformer": partial(_shrink_dit_rope_config, num_single_layers=2, default_axes_dims_rope=[16, 56, 56]),
        },
    )


def _shrink_sd3_transformer(config: dict) -> dict:
    config["num_layers"] = 2
    config["attention_head_dim"] = 32
    config["num_attention_heads"] = 4
    config["caption_projection_dim"] = 128
    config["dual_attention_layers"] = [0]
    return config


def tiny_sd3_builder() -> str:
    return build_tiny_from_configs(
        "StableDiffusion3Pipeline",
        "stabilityai/stable-diffusion-3.5-medium",
        transform={
            "text_encoder": _shrink_flux_clip_text_encoder,
            "text_encoder_2": _shrink_flux_clip_text_encoder,
            "text_encoder_3": _shrink_flux_t5_text_encoder,
            "transformer": _shrink_sd3_transformer,
        },
    )


def tiny_sdxl_builder() -> str:
    # The UNet's architecture (block_out_channels, transformer_layers_per_block, etc.)
    # is hardcoded in SDXLUNet2DConditionModel rather than read from config, so it
    # can't be shrunk here; only the two CLIP text encoders are reduced.
    return build_tiny_from_configs(
        "StableDiffusionXLPipeline",
        "stabilityai/stable-diffusion-xl-base-1.0",
        transform={
            "text_encoder": _shrink_flux_clip_text_encoder,
            "text_encoder_2": _shrink_flux_clip_text_encoder,
        },
    )


def tiny_flux2_builder() -> str:
    def shrink_text_encoder(config: dict) -> dict:
        config["tie_word_embeddings"] = False
        config["text_config"]["num_hidden_layers"] = 3
        config["text_config"]["hidden_size"] = 32
        config["text_config"]["intermediate_size"] = 64
        config["text_config"]["num_attention_heads"] = 2
        config["text_config"]["head_dim"] = 16
        config["text_config"]["num_key_value_heads"] = 2
        config["text_config"]["text_encoder_out_layers"] = [0, 1, 2]
        config["vision_config"]["num_hidden_layers"] = 2
        config["vision_config"]["intermediate_size"] = 64
        config["vision_config"]["num_attention_heads"] = 2
        config["vision_config"]["head_dim"] = 16
        return config

    return build_tiny_from_configs(
        "Flux2Pipeline",
        "black-forest-labs/FLUX.2-dev",
        transform={
            "text_encoder": shrink_text_encoder,
            "transformer": partial(_shrink_dit_rope_config, num_single_layers=2, joint_attention_dim=96),
        },
    )


def _shrink_krea2_text_encoder(config: dict) -> dict:
    tc = config["text_config"]
    old_head_dim = tc["head_dim"]
    tc["num_hidden_layers"] = 3
    tc["hidden_size"] = 32
    tc["intermediate_size"] = 64
    tc["num_attention_heads"] = 2
    tc["num_key_value_heads"] = 2
    tc["head_dim"] = 16
    if "rope_parameters" in tc:
        rp = tc["rope_parameters"]
        if "mrope_section" in rp:
            factor = old_head_dim / 16
            rp["mrope_section"] = [max(1, round(d / factor)) for d in rp["mrope_section"]]
    vc = config["vision_config"]
    vc["depth"] = 2
    vc["intermediate_size"] = 64
    vc["num_heads"] = 2
    vc["out_hidden_size"] = 32
    if "deepstack_visual_indexes" in vc:
        vc["deepstack_visual_indexes"] = [0, 1]
    return config


def _shrink_krea2_transformer(config: dict) -> dict:
    config["num_layers"] = 2
    config["attention_head_dim"] = 32
    config["num_attention_heads"] = 4
    config["num_key_value_heads"] = 2
    config["intermediate_size"] = 128
    config["timestep_embed_dim"] = 32
    config["text_hidden_dim"] = 32
    config["num_text_layers"] = 3
    config["text_num_attention_heads"] = 2
    config["text_num_key_value_heads"] = 2
    config["text_intermediate_size"] = 64
    config["num_layerwise_text_blocks"] = 1
    config["num_refiner_text_blocks"] = 1
    config["axes_dims_rope"] = [8, 12, 12]
    return config


def _shrink_krea2_vae(config: dict) -> dict:
    config["base_dim"] = 32
    return config


def _patch_krea2_model_index(config: dict) -> dict:
    config["text_encoder_select_layers"] = [0, 1, 2]
    return config


def tiny_krea2_builder() -> str:
    """Build a tiny Krea2 model with random weights using diffusers building blocks."""
    return build_tiny_from_configs(
        "Krea2Pipeline",
        "krea/Krea-2-Turbo",
        transform={
            None: _patch_krea2_model_index,
            "text_encoder": _shrink_krea2_text_encoder,
            "transformer": _shrink_krea2_transformer,
            "vae": _shrink_krea2_vae,
        },
    )


_WAN_TEXT_DIM = 128


def _shrink_wan_umt5_text_encoder(config: dict) -> dict:
    config["num_layers"] = 2
    config["num_decoder_layers"] = 2
    config["d_model"] = _WAN_TEXT_DIM
    config["d_ff"] = 64
    config["num_heads"] = 4
    return config


def _shrink_wan_vae(config: dict) -> dict:
    config["base_dim"] = 12
    config["num_res_blocks"] = 1
    if "decoder_base_dim" in config:
        config["decoder_base_dim"] = 12
    return config


def _shrink_wan_transformer(config: dict) -> dict:
    config["num_layers"] = 4
    config["attention_head_dim"] = 32
    config["num_attention_heads"] = 4
    config["ffn_dim"] = 64
    config["freq_dim"] = 32
    config["text_dim"] = _WAN_TEXT_DIM
    return config


def tiny_wan_builder() -> str:
    """Build a tiny Wan2.2 TI2V model with random weights."""
    return build_tiny_from_configs(
        "WanPipeline",
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        transform={
            "text_encoder": _shrink_wan_umt5_text_encoder,
            "vae": _shrink_wan_vae,
            "transformer": _shrink_wan_transformer,
        },
    )


def tiny_kandinsky_image_sr_builder() -> str:
    """Build a tiny random Kandinsky ImageSR bundle once; later calls reuse it."""
    bundle = Path(_get_tiny_model_path("KandinskyImageSRPipeline")) / "bundle"
    if not (bundle / "model_index.json").exists():
        write_tiny_bundle(bundle, baked_visual_modulation=True)
    return str(bundle)
