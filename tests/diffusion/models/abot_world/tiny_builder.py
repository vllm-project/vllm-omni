# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local random-weight ABot-World Iris checkpoint for tests.

Writes the files ``ABotWorldCausalPipeline`` loads, in the released checkpoint
layout, with reduced widths and no download. Weights come from a seeded
generator, so two builds with the same seed are byte-identical.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import regex as re
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.processors import TemplateProcessing
from transformers import T5TokenizerFast

DIM = 128
NUM_HEADS = 2
NUM_LAYERS = 2
FFN_DIM = 256
FREQ_DIM = 32
TEXT_DIM = 64
LATENT_CHANNELS = 48
PATCH_SIZE = (1, 2, 2)
CONTROL_IN_DIM = 32
CONTROL_DOWNSCALE = 16
LOCAL_ATTN_FRAMES = 6

TEXT_ENCODER_CONFIG = {"d_model": TEXT_DIM, "d_kv": 32, "d_ff": 128, "num_layers": 2, "num_heads": 2, "vocab_size": 64}
VAE_CONFIG = {"base_dim": 16, "decoder_base_dim": 16}

TRANSFORMER_CONFIG = {
    "_class_name": "CausalWanModel",
    "model_type": "ci2v",
    "dim": DIM,
    "num_heads": NUM_HEADS,
    "num_layers": NUM_LAYERS,
    "ffn_dim": FFN_DIM,
    "freq_dim": FREQ_DIM,
    "text_dim": TEXT_DIM,
    "in_dim": LATENT_CHANNELS,
    "out_dim": LATENT_CHANNELS,
    "eps": 1e-06,
    "text_len": 512,
    "num_frame_per_block": 3,
    "local_attn_size": LOCAL_ATTN_FRAMES,
    "sink_size": 0,
    "use_relative_rope": True,
    "act_control_in_dim": CONTROL_IN_DIM,
    "downscale_factor_control_adapter": CONTROL_DOWNSCALE,
}

_SPECIAL_PIECES = ("<pad>", "</s>", "<unk>")
_TEXT_PIECES = ("▁", *"abcdefghijklmnopqrstuvwxyz0123456789")


def _transformer_shapes() -> dict[str, tuple[int, ...]]:
    """Parameter shapes of the released Iris checkpoint, at the reduced widths."""
    shapes: dict[str, tuple[int, ...]] = {
        "patch_embedding.weight": (DIM, LATENT_CHANNELS, *PATCH_SIZE),
        "patch_embedding.bias": (DIM,),
        "act_control_adapter.conv.weight": (DIM, CONTROL_IN_DIM * CONTROL_DOWNSCALE**2, 2, 2),
        "act_control_adapter.conv.bias": (DIM,),
        "act_control_adapter.residual_blocks.0.conv1.weight": (DIM, DIM, 3, 3),
        "act_control_adapter.residual_blocks.0.conv1.bias": (DIM,),
        "act_control_adapter.residual_blocks.0.conv2.weight": (DIM, DIM, 3, 3),
        "act_control_adapter.residual_blocks.0.conv2.bias": (DIM,),
        "time_embedding.0.weight": (DIM, FREQ_DIM),
        "time_embedding.0.bias": (DIM,),
        "time_embedding.2.weight": (DIM, DIM),
        "time_embedding.2.bias": (DIM,),
        "time_projection.1.weight": (6 * DIM, DIM),
        "time_projection.1.bias": (6 * DIM,),
        "text_embedding.0.weight": (DIM, TEXT_DIM),
        "text_embedding.0.bias": (DIM,),
        "text_embedding.2.weight": (DIM, DIM),
        "text_embedding.2.bias": (DIM,),
        "head.head.weight": (LATENT_CHANNELS * math.prod(PATCH_SIZE), DIM),
        "head.head.bias": (LATENT_CHANNELS * math.prod(PATCH_SIZE),),
        "head.modulation": (1, 2, DIM),
    }
    for index in range(NUM_LAYERS):
        block = f"blocks.{index}"
        for attn in ("self_attn", "cross_attn"):
            for proj in ("q", "k", "v", "o"):
                shapes[f"{block}.{attn}.{proj}.weight"] = (DIM, DIM)
                shapes[f"{block}.{attn}.{proj}.bias"] = (DIM,)
            shapes[f"{block}.{attn}.norm_q.weight"] = (DIM,)
            shapes[f"{block}.{attn}.norm_k.weight"] = (DIM,)
        shapes[f"{block}.ffn.0.weight"] = (FFN_DIM, DIM)
        shapes[f"{block}.ffn.0.bias"] = (FFN_DIM,)
        shapes[f"{block}.ffn.2.weight"] = (DIM, FFN_DIM)
        shapes[f"{block}.ffn.2.bias"] = (DIM,)
        shapes[f"{block}.modulation"] = (1, 6, DIM)
        shapes[f"{block}.norm3.weight"] = (DIM,)
        shapes[f"{block}.norm3.bias"] = (DIM,)
    return shapes


def _text_encoder_shapes() -> dict[str, tuple[int, ...]]:
    """Original Wan UMT5 encoder names, as ``_convert_wan_umt5_encoder_state_dict`` expects."""
    cfg = TEXT_ENCODER_CONFIG
    d_model, inner, d_ff = cfg["d_model"], cfg["d_kv"] * cfg["num_heads"], cfg["d_ff"]
    shapes: dict[str, tuple[int, ...]] = {
        "token_embedding.weight": (cfg["vocab_size"], d_model),
        "norm.weight": (d_model,),
    }
    for index in range(cfg["num_layers"]):
        block = f"blocks.{index}"
        shapes[f"{block}.norm1.weight"] = (d_model,)
        for proj in ("q", "k", "v"):
            shapes[f"{block}.attn.{proj}.weight"] = (inner, d_model)
        shapes[f"{block}.attn.o.weight"] = (d_model, inner)
        shapes[f"{block}.norm2.weight"] = (d_model,)
        shapes[f"{block}.ffn.gate.0.weight"] = (d_ff, d_model)
        shapes[f"{block}.ffn.fc1.weight"] = (d_ff, d_model)
        shapes[f"{block}.ffn.fc2.weight"] = (d_model, d_ff)
        shapes[f"{block}.pos_embedding.embedding.weight"] = (32, cfg["num_heads"])
    return shapes


_VAE_TAIL_TO_ORIGINAL = (
    ("norm1.", "residual.0."),
    ("conv1.", "residual.2."),
    ("norm2.", "residual.3."),
    ("conv2.", "residual.6."),
    ("conv_shortcut.", "shortcut."),
)
_VAE_MID_RESNET_TO_ORIGINAL = {
    "norm1.": "residual.0.",
    "conv1.": "residual.2.",
    "norm2.": "residual.3.",
    "conv2.": "residual.6.",
}
_VAE_TOP_LEVEL_TO_ORIGINAL = {
    "quant_conv.": "conv1.",
    "post_quant_conv.": "conv2.",
    "encoder.conv_in.": "encoder.conv1.",
    "decoder.conv_in.": "decoder.conv1.",
    "encoder.norm_out.": "encoder.head.0.",
    "decoder.norm_out.": "decoder.head.0.",
    "encoder.conv_out.": "encoder.head.2.",
    "decoder.conv_out.": "decoder.head.2.",
}


def _vae_tail_to_original(tail: str) -> str:
    for diffusers_name, original_name in _VAE_TAIL_TO_ORIGINAL:
        if tail.startswith(diffusers_name):
            return original_name + tail[len(diffusers_name) :]
    return tail


def wan22_vae_original_name(name: str) -> str:
    """Inverse of the Diffusers conversion plus ``_fix_wan22_residual_vae_keys``."""
    for prefix, original in _VAE_TOP_LEVEL_TO_ORIGINAL.items():
        if name.startswith(prefix):
            return original + name[len(prefix) :]
    if match := re.fullmatch(r"(encoder|decoder)\.mid_block\.resnets\.(\d)\.(\w+\.)(.+)", name):
        side, index, module, rest = match.groups()
        return f"{side}.middle.{2 * int(index)}.{_VAE_MID_RESNET_TO_ORIGINAL[module]}{rest}"
    if match := re.fullmatch(r"(encoder|decoder)\.mid_block\.attentions\.0\.(.+)", name):
        side, rest = match.groups()
        return f"{side}.middle.1.{rest}"
    if match := re.fullmatch(r"encoder\.down_blocks\.(\d+)\.(resnets\.(\d+)|downsampler)\.(.+)", name):
        block, _, layer, tail = match.groups()
        layer = "2" if layer is None else layer
        return f"encoder.downsamples.{block}.downsamples.{layer}.{_vae_tail_to_original(tail)}"
    if match := re.fullmatch(r"decoder\.up_blocks\.(\d+)\.(resnets\.(\d+)|upsampler)\.(.+)", name):
        block, _, layer, tail = match.groups()
        layer = "3" if layer is None else layer
        return f"decoder.upsamples.{block}.upsamples.{layer}.{_vae_tail_to_original(tail)}"
    raise KeyError(f"No Wan2.2 checkpoint name for VAE parameter {name!r}")


def _vae_shapes() -> dict[str, tuple[int, ...]]:
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import OmniAutoencoderKLWan

    config = OmniAutoencoderKLWan.wan22_config(config_overrides=VAE_CONFIG)
    with torch.device("meta"):
        vae = OmniAutoencoderKLWan.from_config(config)
    return {wan22_vae_original_name(name): tuple(param.shape) for name, param in vae.state_dict().items()}


def _random_state_dict(
    shapes: dict[str, tuple[int, ...]], generator: torch.Generator, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """Unit-variance-preserving random weights; norms start at one and biases at zero."""
    tensors = {}
    for name in sorted(shapes):
        shape = shapes[name]
        if name.endswith("gamma") or (len(shape) == 1 and "norm" in name and name.endswith("weight")):
            tensor = torch.ones(shape)
        elif len(shape) == 1:
            tensor = torch.zeros(shape)
        else:
            fan_in = shape[-1] if shape[0] == 1 else math.prod(shape[1:])
            tensor = torch.randn(shape, generator=generator) / math.sqrt(fan_in)
        tensors[name] = tensor.to(dtype).contiguous()
    return tensors


def _save_tokenizer(path: Path) -> None:
    pieces = [(piece, 0.0) for piece in _SPECIAL_PIECES] + [(piece, -1.0) for piece in _TEXT_PIECES]
    if len(pieces) > TEXT_ENCODER_CONFIG["vocab_size"]:
        raise ValueError("Tiny tokenizer vocabulary exceeds the text encoder's vocab_size.")
    tokenizer = Tokenizer(Unigram(pieces, unk_id=_SPECIAL_PIECES.index("<unk>")))
    tokenizer.pre_tokenizer = Metaspace()
    tokenizer.post_processor = TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    T5TokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="</s>", unk_token="<unk>", extra_ids=0
    ).save_pretrained(path)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def tiny_abot_iris_builder(seed: int = 0, model_dir: str | Path | None = None) -> str:
    """Build a random-weight ABot-World Iris checkpoint locally and return its path."""
    root = Path(model_dir) if model_dir is not None else Path(tempfile.mkdtemp(prefix="tiny-abot-iris-"))
    root.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(seed)

    _write_json(root / "config.json", TRANSFORMER_CONFIG)
    save_file(
        _random_state_dict(_transformer_shapes(), generator, torch.bfloat16),
        str(root / "diffusion_pytorch_model.safetensors"),
    )

    _write_json(root / "text_encoder_config.json", TEXT_ENCODER_CONFIG)
    torch.save(
        _random_state_dict(_text_encoder_shapes(), generator, torch.bfloat16), root / "models_t5_umt5-xxl-enc-bf16.pth"
    )
    _save_tokenizer(root / "google" / "umt5-xxl")

    _write_json(root / "vae_config.json", VAE_CONFIG)
    torch.save(_random_state_dict(_vae_shapes(), generator, torch.float32), root / "Wan2.2_VAE.pth")
    return str(root)
