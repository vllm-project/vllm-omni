# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/config.py and
# haru_vllm/haru_vllm/configuration.py @ d3612b0.
"""Haru configuration.

``HaruConfig`` is the Hugging Face config vLLM reads from ``config.json``; its
``text_config`` is the Qwen3.5 backbone. ``HaruConfig.spec`` returns the frozen
``HaruSpec`` that the audio modules (codec, MeanFlow head, prompt) read.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import regex as re
from transformers import AutoConfig, PretrainedConfig, Qwen3_5MoeTextConfig, Qwen3_5TextConfig

_BACKBONES: dict[str, type[PretrainedConfig]] = {
    "qwen3_5_text": Qwen3_5TextConfig,
    "qwen3_5_moe_text": Qwen3_5MoeTextConfig,
}

# Shared CUDA-graph batch buckets for MeanFlowHead, TritonCodecPool, and HaruRuntime warmup.
DEFAULT_GRAPH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128)


def _build_lm_config(params: dict[str, Any]) -> PretrainedConfig:
    model_type = params.get("model_type", "qwen3_5_text")
    config_cls = _BACKBONES.get(model_type)
    if config_cls is None:
        raise ValueError(f"unsupported Haru LM backbone model_type={model_type!r}")
    accepted = inspect.signature(config_cls.__init__).parameters
    return config_cls(**{k: v for k, v in params.items() if k in accepted})


def expert_quantization(quantization: dict[str, Any], num_layers: int) -> dict[str, Any]:
    """Translate Haru's ``quantized_modules`` NVFP4 config into vLLM's ModelOpt MIXED_PRECISION format.

    vLLM ignores ``quantized_modules`` and would treat every linear layer as NVFP4;
    mapping only the routed MoE experts to ``quantized_layers`` keeps attention,
    linear attention, shared experts, embeddings, lm_head, and audio modules in bfloat16.
    """
    modules = quantization.get("quantized_modules")
    if not modules:
        return quantization
    if quantization.get("quant_algo") != "NVFP4" or not all(".mlp.experts." in name for name in modules):
        raise ValueError(f"unsupported Haru quantization: {quantization.get('quant_algo')} of {modules}")
    recipe = {"quant_algo": "NVFP4", "group_size": int(quantization.get("group_size", 16))}
    layer_indices = sorted(
        {
            int(match.group(1))
            for name in modules
            if (match := re.search(r"\.layers\.(\d+)\.", name)) is not None and 0 <= int(match.group(1)) < num_layers
        }
    )
    if not layer_indices:
        layer_indices = list(range(num_layers))
    return {
        "quant_method": "modelopt",
        **recipe,
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {f"model.layers.{i}.mlp.experts.0.gate_proj": recipe for i in layer_indices},
    }


def _pick(cls, params: dict[str, Any]):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in params.items() if k in known})


@dataclass(frozen=True)
class HaruCodecConfig:
    """VibeVoice acoustic codec: 24 kHz waveform <-> continuous latents."""

    latent_dim: int = 64
    base_channels: int = 32
    ratios: tuple[int, ...] = (8, 5, 5, 4, 2, 2)  # upsampling order
    encoder_depths: tuple[int, ...] = (3, 3, 3, 3, 3, 3, 8)
    decoder_depths: tuple[int, ...] = (8, 3, 3, 3, 3, 3, 3)
    norm_eps: float = 1e-5
    latent_std: float = 0.5

    @property
    def frame_samples(self) -> int:
        samples = 1
        for ratio in self.ratios:
            samples *= ratio
        return samples


@dataclass(frozen=True)
class HaruHeadConfig:
    """MeanFlow head: LM hidden state -> next audio latent."""

    hidden_size: int = 2560
    latent_dim: int = 64
    num_layers: int = 4
    ffn_ratio: float = 3.0
    norm_eps: float = 1e-5
    interval_embed: float = 7.0
    num_steps: int = 1
    guidance_scale: float = 1.5
    guidance_range: tuple[float, float] = (1.0, 2.0)


@dataclass(frozen=True)
class HaruSpec:
    """The checkpoint configuration as the audio modules read it."""

    sample_rate: int = 24_000
    frame_samples: int = 3200
    latent_dim: int = 64
    pad_token_id: int = 248076
    eop_token_id: int = 248071
    dtype: str = "bfloat16"
    lm: dict[str, Any] = field(default_factory=dict)
    codec: HaruCodecConfig = field(default_factory=HaruCodecConfig)
    head: HaruHeadConfig = field(default_factory=HaruHeadConfig)
    router_bias: bool | dict[str, Any] | None = None

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.frame_samples

    @property
    def hidden_size(self) -> int:
        return int(self.lm["hidden_size"])

    @property
    def eos_token_id(self) -> int | None:
        eos = self.lm.get("eos_token_id")
        return None if eos is None else int(eos)

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> HaruSpec:
        if params.get("model_type", "haru") != "haru":
            raise ValueError(f"not a Haru checkpoint (model_type={params.get('model_type')!r})")
        params = dict(params)
        codec = dict(params.pop("codec", None) or {})
        head = dict(params.pop("head", None) or {})
        for key in ("ratios", "encoder_depths", "decoder_depths"):
            if key in codec:
                codec[key] = tuple(codec[key])
        if "guidance_range" in head:
            head["guidance_range"] = tuple(head["guidance_range"])
        spec = _pick(cls, {**params, "codec": _pick(HaruCodecConfig, codec), "head": _pick(HaruHeadConfig, head)})
        if spec.codec.frame_samples != spec.frame_samples:
            raise ValueError("codec ratios do not match frame_samples")
        return spec

    @classmethod
    def from_file(cls, path: str | Path) -> HaruSpec:
        return cls.from_dict(json.loads(Path(path).read_text()))


class HaruConfig(PretrainedConfig):
    """Hugging Face config of a Haru checkpoint (``model_type="haru"``)."""

    model_type = "haru"
    sub_configs = {"text_config": AutoConfig}

    def __init__(self, lm: dict[str, Any] | None = None, text_config=None, **kwargs):
        if isinstance(text_config, PretrainedConfig):
            self.text_config = text_config
        else:
            self.text_config = _build_lm_config(dict(text_config or lm or {}))
        self.lm = dict(lm or {})
        super().__init__(**kwargs)

    def __setattr__(self, name: str, value: Any) -> None:
        # vLLM re-applies quantization_config from config.json after construction.
        if name == "quantization_config" and isinstance(value, dict) and value:
            num_layers = getattr(getattr(self, "text_config", None), "num_hidden_layers", None)
            if num_layers is not None:
                value = expert_quantization(value, int(num_layers))
        super().__setattr__(name, value)

    def get_text_config(self, *args, **kwargs) -> PretrainedConfig:
        return self.text_config

    @property
    def spec(self) -> HaruSpec:
        params = {k: v for k, v in self.to_dict().items() if k not in ("text_config", "model_type")}
        return HaruSpec.from_dict(params)


__all__ = ["HaruCodecConfig", "HaruConfig", "HaruHeadConfig", "HaruSpec", "expert_quantization"]
