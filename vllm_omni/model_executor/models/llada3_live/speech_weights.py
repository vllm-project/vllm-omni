# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2025-2026 SGLang-Omni Team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted for vLLM-Omni from inclusionAI/LLaDA3.0-Live@978590d, hf/llada_live_tts.
"""Local published Talker safetensors layout and conditioning."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .speech_layers import AcousticDecoder, CodecBackbone, TextEmbedding, WaveDecoder


def keys(prefix, n):
    return [f"{prefix}_{i}_{side}" for i in range(n) for side in ("k", "v")]


def waveform_states():
    states = [(name, [1, 16, 72, 64]) for name in keys("past_kv", 8)]
    conv = [(512, 2)] + [(1024, 6)] * 3
    overlap = []
    for i, stride in enumerate((8, 5, 4, 3)):
        channels = 768 >> i
        conv.extend((channels, n) for n in (6, 18, 54))
        overlap.append((f"transconv_overlap_{i}", [1, channels, stride]))
    conv.append((96, 6))
    return states + [(f"conv_state_{i}", [1, c, n]) for i, (c, n) in enumerate(conv)] + overlap


def read(path):
    return json.loads(path.read_text())


def require(config, **fields):
    for name, value in fields.items():
        if config.get(name) != value:
            raise ValueError(f"Unsupported {name}: expected {value}, got {config.get(name)}")


class Checkpoint:
    def __init__(self, root):
        self.tokenizer = Path(root)
        self.weights = self.tokenizer / "model.safetensors"
        config = self.config = read(self.tokenizer / "config.json")
        require(
            config,
            model_type="llada3_live_talker",
            architectures=["LLaDA3LiveTalkerForConditionalGeneration"],
            sample_rate=24000,
            samples_per_frame=1920,
        )
        self.talker = config["talker_config"]
        self.speakers = config["speakers"]
        self.mtp = config["mtp_config"]
        self.feedback = config["feedback_codebooks"]
        if not self.speakers or self.feedback not in (2, 16):
            raise ValueError("Expected a speaker table and 2 or 16 feedback codebooks")
        require(
            self.mtp,
            backbone_dim=2048,
            dim=1024,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            num_codebooks=16,
            vocab_size=2048,
            shared_layers=4,
            norm_eps=1e-6,
            rope_theta=1e6,
            attention_gate=True,
            residual_stream=True,
        )
        require(
            self.talker,
            num_hidden_layers=28,
            hidden_size=2048,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            rope_theta=1e6,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            codec_eos_token_id=2150,
            vocab_size=3072,
        )
        require(config, tts_pad_token_id=151671)
        require(
            config["decoder_config"],
            num_hidden_layers=8,
            head_dim=64,
            rope_theta=10000,
            num_quantizers=16,
            sliding_window=72,
            upsample_rates=[8, 5, 4, 3],
            upsampling_ratios=[2, 2],
        )
        for file in (
            self.weights,
            self.tokenizer / "tokenizer.json",
            self.tokenizer / "tokenizer_config.json",
        ):
            if not file.is_file():
                raise FileNotFoundError(file)

    @torch.inference_mode()
    def conditioning(self, embedding, codec):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.tokenizer / "tokenizer.json"))
        ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False).ids
        if len(ids) != 3:
            raise ValueError("Unexpected assistant role tokenization")
        role = embedding(torch.tensor([ids]))
        start, end, pad = embedding(
            torch.tensor([[self.config["tts_" + s + "_token_id"] for s in ("bos", "eos", "pad")]])
        ).split(1, 1)

        tc = self.talker
        result = {
            "pad": pad,
            "eos": end,
            "codec_bos": codec[tc["codec_bos_id"]].reshape(1, 1, -1),
        }
        for speaker, spec in self.speakers.items():
            for lang in ("chinese", "english", "auto"):
                middle = [tc["codec_think_bos_id"]]
                if lang == "auto":
                    control = [tc["codec_nothink_id"]] + middle
                else:
                    control = [tc["codec_think_id"]] + middle + [tc["codec_language_id"][lang]]
                control.extend((tc["codec_think_eos_id"], int(spec["id"])))
                header = torch.cat(
                    (
                        role,
                        codec[control][None] + pad,
                        codec[tc["codec_pad_id"]] + start,
                    ),
                    1,
                )
                result[f"header_{speaker.lower()}_{lang}"] = header
        return {k: v.clone().contiguous() for k, v in result.items()}, codec[2158].clone()

    def load(self, *, paged=False):
        # Read each tensor once. Prefix prefill and the acoustic step share
        # the same 19 MTP layers, including their projection weights.
        text, backbone, acoustic, decoder = {}, {}, {}, {}
        with safe_open(self.weights, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                if key.startswith("speech_decoder."):
                    decoder[key.removeprefix("speech_decoder.")] = weights.get_tensor(key).bfloat16().float()
                    continue
                name = key.removeprefix("talker.")
                if name.startswith(("model.text_embedding.", "text_projection.")):
                    target = text
                elif name.startswith(("codec_head.", "model.layers.", "model.norm.")):
                    target = backbone
                elif name.startswith(("mtp.", "feedback.", "model.codec_embedding.")):
                    target = acoustic
                else:
                    continue
                tensor = weights.get_tensor(key)
                target[name] = tensor.bfloat16() if paged and target is backbone else tensor.float()
        embedding = TextEmbedding(text)
        conditioning, segment = self.conditioning(embedding, acoustic["model.codec_embedding.weight"])
        conditioning["segment"] = segment.view(1, 1, -1)
        return (
            embedding,
            backbone if paged else CodecBackbone(backbone),
            AcousticDecoder(acoustic, WaveDecoder(decoder), self.feedback),
            conditioning,
        )

    def streaming_wave(self, device, count):
        """Pack the compatible LLaDA waveform weights using Qwen3-TTS's decoder."""
        from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
            Qwen3TTSTokenizerV2DecoderConfig,
        )
        from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
            Qwen3TTSTokenizerV2Decoder,
        )
        from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import StreamingCodecDecoder

        with torch.device("meta"):
            decoder = Qwen3TTSTokenizerV2Decoder(Qwen3TTSTokenizerV2DecoderConfig(**self.config["decoder_config"]))
        with safe_open(self.weights, framework="pt", device="cpu") as weights:
            state = {
                key.removeprefix("speech_decoder."): weights.get_tensor(key).bfloat16().to(device, torch.float32)
                for key in weights.keys()
                if key.startswith("speech_decoder.")
            }
        decoder.load_state_dict(state, assign=True)
        return StreamingCodecDecoder(decoder, count, dtype=torch.float32)
