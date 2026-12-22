# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForMultimodalLM
from transformers import AutoConfig as HfAutoConfig
from vllm.config.vllm import set_current_vllm_config
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.registry import ModelRegistry
from vllm.transformers_utils.processors.bagel import BagelProcessor

from tests.model_tests.model_builders.utils import (
    TINY_CONFIGS_DIR,
    get_tiny_model_path,
    get_vllm_config,
    map_vllm_weights_to_hf,
    stub_vllm_parallel_state,
    unfuse_packed_state_dict,
)
from vllm_omni.diffusion.models.bagel.autoencoder import AutoEncoder
from vllm_omni.diffusion.models.bagel.pipeline_bagel import default_ae_params
from vllm_omni.model_executor.models.bagel.bagel import (
    OmniBagelForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import (
    Qwen3TTSConfig,
)
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import (
    Qwen3TTSTalkerForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Config,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Model,
)


### Omni models / multi-stage Diffusion Models
def build_bagel_ema_state_dict(model_dir: str) -> dict[str, torch.Tensor]:
    """Create the EMA tensors for a Bagel tiny model."""
    # NOTE: model_dir here is the tiny model dir with the small config
    # that we want to generate the randomly initialized EMA tensors for
    vllm_config = get_vllm_config(model_dir, trust_remote_code=True)
    with set_current_vllm_config(vllm_config):
        model = OmniBagelForConditionalGeneration(vllm_config=vllm_config, prefix="")

    sd = model.state_dict()
    # vit_pos_embed.pos_embed is a buffer needed by DiT loader
    sd["vit_pos_embed.pos_embed"] = model.vit_pos_embed.pos_embed

    ckpt = unfuse_packed_state_dict(sd, OmniBagelForConditionalGeneration.packed_modules_mapping)

    # This is a DiT-only module not present in the OmniBagel for cond gen class
    # so for now we calculate the values directly based on the config
    hf_cfg = vllm_config.model_config.hf_config
    H = hf_cfg.llm_config.hidden_size
    lpd = hf_cfg.latent_patch_size**2 * hf_cfg.vae_config["z_channels"]
    ckpt["llm2vae.weight"] = torch.zeros(lpd, H)
    ckpt["llm2vae.bias"] = torch.zeros(lpd)

    # Ensure that the checkpoint is valid by making sure it's reloadable
    model.load_weights(ckpt.items())
    return ckpt


def tiny_bagel_builder() -> str:
    """Build a tiny Bagel model."""
    model_name = "bagel"
    ref_model = "ByteDance-Seed/BAGEL-7B-MoT"
    model_dir = get_tiny_model_path(model_name)
    model_dir_path = Path(model_dir)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    cfg_dir = TINY_CONFIGS_DIR / model_name

    with open(cfg_dir / "config.json") as cfg_ptr:
        cfg = json.load(cfg_ptr)

    # Ensure each subconfig exists and copy it into the model dir
    shutil.copytree(cfg_dir, model_dir_path, dirs_exist_ok=True)

    # Save the Bagel processor (uses a smaller image size)
    image_size = cfg["vit_config"]["image_size"]
    proc = BagelProcessor.from_pretrained(ref_model)
    proc.image_processor.size = {"height": image_size, "width": image_size}
    proc.save_pretrained(model_dir)

    # Save the Autoencoder tensors
    ae = AutoEncoder(default_ae_params())
    save_file(ae.state_dict(), model_dir_path / "ae.safetensors")

    # Save the ema tensors; the easiest way to create this is
    # through the vLLM module, so we need to stub the parallel
    # state and create a vllm config context.
    with stub_vllm_parallel_state():
        ema_state_dict = build_bagel_ema_state_dict(model_dir)
    save_file(ema_state_dict, model_dir_path / "ema.safetensors")
    torch.set_default_dtype(prev_dtype)
    return model_dir


def _build_tiny_qwen3_omni(*, enable_audio_output: bool) -> str:
    """Build a Qwen3Omni model (thinker only or multistage)."""
    model_id = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    suffix = "qwen3_omni" if enable_audio_output else "qwen3_omni_thinker"
    model_dir = get_tiny_model_path(suffix)
    config = AutoConfig.from_pretrained(TINY_CONFIGS_DIR / "qwen3_omni")
    # If enable_audio_output is True, we run thinker only
    config.enable_audio_output = enable_audio_output
    model = AutoModelForMultimodalLM.from_config(config).to(torch.bfloat16)
    model.save_pretrained(model_dir)
    snapshot_download(
        model_id,
        allow_patterns=["tokenizer*", "merges.txt", "vocab.json", "preprocessor_config.json", "chat_template*"],
        local_dir=model_dir,
    )
    return model_dir


def tiny_qwen3_omni_builder() -> str:
    """Build a tiny Qwen3Omni model with all 3 stages."""
    return _build_tiny_qwen3_omni(enable_audio_output=True)


def tiny_qwen3_omni_thinker_builder() -> str:
    """Build a tiny thinker-only Qwen3Omni model."""
    return _build_tiny_qwen3_omni(enable_audio_output=False)


def tiny_qwen3_tts_builder() -> str:
    """Build a tiny Qwen3-TTS model with random weights."""
    ref_model = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    model_dir = get_tiny_model_path("qwen3_tts")
    model_dir_path = Path(model_dir)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    # Copy configs out of the tiny configs dir
    shutil.copytree(TINY_CONFIGS_DIR / "qwen3_tts", model_dir_path, dirs_exist_ok=True)

    # Download unmodified artifacts / tokenizer, etc
    snapshot_download(
        ref_model,
        allow_patterns=["tokenizer*", "merges.txt", "vocab.json"],
        local_dir=model_dir,
    )

    # Build the speech tokenizer
    tok_subdir = "speech_tokenizer"
    tok_config = Qwen3TTSTokenizerV2Config.from_pretrained(model_dir, subfolder=tok_subdir)
    tts_tok = Qwen3TTSTokenizerV2Model(tok_config)
    save_file(tts_tok.state_dict(), os.path.join(model_dir, tok_subdir, "model.safetensors"))

    # Build the model weights using the vLLM model definition
    HfAutoConfig.register("qwen3_tts", Qwen3TTSConfig)
    ModelRegistry.register_model(
        "Qwen3TTSForConditionalGeneration",
        Qwen3TTSTalkerForConditionalGeneration,
    )
    with stub_vllm_parallel_state():
        vllm_config = get_vllm_config(model_dir, trust_remote_code=True)
        with set_current_vllm_config(vllm_config):
            model = Qwen3TTSTalkerForConditionalGeneration(vllm_config=vllm_config, prefix="")
        sd = model.state_dict()
        talker_state_dict = unfuse_packed_state_dict(sd, Qwen3ForCausalLM.packed_modules_mapping)
        # We need to reverse map the vLLM module mapping to get the original dict format back
        talker_state_dict = map_vllm_weights_to_hf(
            talker_state_dict,
            Qwen3TTSTalkerForConditionalGeneration,
        )

        # Ensure that the checkpoint is valid by making sure it's reloadable
        model.load_weights(talker_state_dict.items())
    save_file(talker_state_dict, model_dir_path / "model.safetensors")

    torch.set_default_dtype(prev_dtype)
    return model_dir
