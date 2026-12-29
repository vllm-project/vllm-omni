# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Minimal, offline SenseNova-Vision tokenizer checkpoint for CPU tests."""

import json
from pathlib import Path

from vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision import (
    VLLMSenseNovaVisionTokenizer,
    bytes_to_unicode,
)


def make_sensenova_tokenizer(root: Path) -> VLLMSenseNovaVisionTokenizer:
    # Keep all byte values for round trips and a sparse subset of the real IDs.
    vocab = {char: idx for idx, char in bytes_to_unicode().items()}
    tokens = {
        149632: "<frame>",
        149633: "</frame>",
        149634: "<quat>",
        149635: "</quat>",
        149643: "<-999>",
        150742: "<100>",
        151643: "<|endoftext|>",
        151644: "<|im_start|>",
        151645: "<|im_end|>",
        151652: "<|vision_start|>",
        151653: "<|vision_end|>",
        151655: "<|image_pad|>",
        151660: "<|fim_middle|>",
        151664: "<|file_sep|>",
    }
    config = {
        "tokenizer_class": "VLLMSenseNovaVisionTokenizer",
        "additional_special_tokens": [text for idx, text in tokens.items() if idx < 151657],
        "added_tokens_decoder": {idx: {"content": text, "special": idx < 151657} for idx, text in tokens.items()},
    }
    (root / "vocab.json").write_text(json.dumps(vocab))
    (root / "merges.txt").write_text("#version: 0.2\n")
    (root / "tokenizer_config.json").write_text(json.dumps(config))
    return VLLMSenseNovaVisionTokenizer.from_pretrained(str(root), local_files_only=True)
