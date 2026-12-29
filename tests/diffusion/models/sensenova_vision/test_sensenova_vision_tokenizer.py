# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for the SenseNova-Vision tokenizer vocab sizing.

The SenseNova-Vision-7B-MoT LLM has ``vocab_size = 152064`` (``llm_config.json``)
and its ``ema.safetensors`` embedding/head weights have exactly 152064 rows.
Every token id the model embeds must therefore be ``< 152064``.

The checkpoint's stock ``AutoTokenizer`` path renumbers the 2033 added tokens
(ids 149632-151664) to 151643-153675, pushing the four BAGEL control tokens past
the embedding rows.  ``vllm-omni`` ships ``VLLMSenseNovaVisionTokenizer`` (see
``vllm_omni/diffusion/models/sensenova_vision/tokenization_sensenova_vision.py``)
which preserves ids verbatim.  ``SenseNovaVisionPipeline`` now constructs it
**in-process** and injects it into the BAGEL core via the ``tokenizer`` kwarg, so
**no file in the checkpoint directory is ever created or modified**.

The CPU tests use a small byte vocabulary with sparse checkpoint IDs.
An additional integration test checks a local tokenizer when available.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoTokenizer

from tests.helpers.sensenova_vision import make_sensenova_tokenizer
from vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision import (
    VLLMSenseNovaVisionTokenizer,
    register_vllm_sensenova_vision_tokenizer,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]

# The LLM's embedding/head row count (``llm_config.json`` vocab_size).
EMBEDDING_SIZE = 152064

# The four control tokens BAGEL relies on (via ``BagelPipeline.add_special_tokens``).
_CONTROL_TOKENS = {
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<|vision_start|>": 151652,
    "<|vision_end|>": 151653,
}


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory) -> VLLMSenseNovaVisionTokenizer:
    return make_sensenova_tokenizer(tmp_path_factory.mktemp("sensenova"))


def test_pose_tokens_survive_control_token_filtering(tokenizer):
    ids = [149632, 149634, 149643, 150742, 149635, 149633, 151645]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "<frame><quat><-999><100></quat></frame>"


def test_auto_tokenizer_registration(tokenizer, tmp_path):
    register_vllm_sensenova_vision_tokenizer()
    register_vllm_sensenova_vision_tokenizer()
    loaded = AutoTokenizer.from_pretrained(tokenizer.name_or_path, local_files_only=True, trust_remote_code=False)
    assert isinstance(loaded, VLLMSenseNovaVisionTokenizer)
    prompt = "<|im_start|>Hello <|image_pad|><|fim_middle|><100><|im_end|>"
    ids = loaded.encode(prompt, add_special_tokens=False)
    assert ids[-4:] == [151655, 151660, 150742, 151645]
    assert loaded.decode(ids, skip_special_tokens=False) == prompt
    # Ordinary Qwen2 tokenizers must keep their original mapping.
    from transformers import Qwen2Config

    (tmp_path / "config.json").write_text('{"model_type": "qwen2"}')
    (tmp_path / "vocab.json").write_text('{"a": 0}')
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    qwen = AutoTokenizer.from_pretrained(str(tmp_path), config=Qwen2Config(), local_files_only=True)
    assert not isinstance(qwen, VLLMSenseNovaVisionTokenizer)


def test_tokenizer_is_custom_class(tokenizer: VLLMSenseNovaVisionTokenizer) -> None:
    """The tokenizer constructed by the pipeline is our id-preserving class."""
    assert type(tokenizer).__name__ == "VLLMSenseNovaVisionTokenizer"
    # `len` must be the true used id span (max_id + 1), not the key count.
    assert len(tokenizer) == 151665


def test_control_token_ids_are_in_vocab(tokenizer: VLLMSenseNovaVisionTokenizer) -> None:
    """The four BAGEL control tokens keep their checkpoint ids (< 152064)."""
    for token, expected_id in _CONTROL_TOKENS.items():
        actual_id = tokenizer.convert_tokens_to_ids(token)
        assert actual_id == expected_id, f"{token} renumbered to {actual_id}"
        assert actual_id < EMBEDDING_SIZE, f"{token} id {actual_id} >= {EMBEDDING_SIZE} rows"


def test_control_ids_match_reference_order(tokenizer: VLLMSenseNovaVisionTokenizer) -> None:
    """bos/eos = 151644/151645 match the reference repo's appended order."""
    ids = [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>")]
    assert ids == [151644, 151645]


def test_encode_renders_control_ids(tokenizer: VLLMSenseNovaVisionTokenizer) -> None:
    """Encoding a prompt renders the *verbatim* control ids (no renumbering)."""
    encoded = tokenizer("<|im_start|>Hello<|im_end|>", add_special_tokens=False)["input_ids"]
    assert encoded[0] == 151644, f"expected im_start first, got {encoded}"
    assert encoded[-1] == 151645, f"expected im_end last, got {encoded}"
    assert all(0 <= tid < EMBEDDING_SIZE for tid in encoded)


def test_non_special_added_tokens_stay_verbatim(tokenizer: VLLMSenseNovaVisionTokenizer) -> None:
    """Added tokens (special and not) keep ids within the 152064 rows."""
    for token in ("<|file_sep|>", "<100>", "<-999>"):
        tid = tokenizer.convert_tokens_to_ids(token)
        assert tid < EMBEDDING_SIZE, f"{token} id {tid} >= {EMBEDDING_SIZE}"
        assert tid >= 149632, f"{token} id {tid} unexpectedly renumbered to {tid}"


def test_tokenizer_len_stays_within_vocab(tokenizer: VLLMSenseNovaVisionTokenizer) -> None:
    """len(tokenizer) must not push vocab_size above the 152064 rows."""
    assert len(tokenizer) <= EMBEDDING_SIZE, f"len {len(tokenizer)} > {EMBEDDING_SIZE}"


def test_vocab_size_matches_embedding_rows(tokenizer: VLLMSenseNovaVisionTokenizer) -> None:
    """max(vocab, len(tok), max_ctl+1) == 152064 matches the checkpoint weights."""
    inflate = max(
        EMBEDDING_SIZE,
        len(tokenizer),
        max(tokenizer.convert_tokens_to_ids(t) for t in _CONTROL_TOKENS) + 1,
    )
    assert inflate == EMBEDDING_SIZE, f"vocab inflated to {inflate}"


def test_local_checkpoint_token_ids():
    root: Path | None
    override = os.getenv("SENSENOVA_VISION_MODEL_PATH")
    if override:
        root = Path(override)
    else:
        candidates = [
            path
            for owner in ("sensenova", "RzZ")
            for path in sorted(Path(HF_HUB_CACHE).glob(f"models--{owner}--SenseNova-Vision-7B-MoT/snapshots/*"))
        ]
        files = ("tokenizer_config.json", "vocab.json", "merges.txt")
        root = next((p for p in candidates if all((p / name).is_file() for name in files)), None)
        if root is None:
            pytest.skip("No complete SenseNova-Vision tokenizer in the local cache")

    loaded = VLLMSenseNovaVisionTokenizer.from_pretrained(str(root), local_files_only=True)
    assert len(loaded) == 151665
    assert max(loaded.get_vocab().values()) < EMBEDDING_SIZE
    ids = loaded.encode("<|im_start|>Hello<|im_end|>", add_special_tokens=False)
    assert (ids[0], ids[-1]) == (151644, 151645)
    for token, expected_id in _CONTROL_TOKENS.items():
        assert loaded.convert_tokens_to_ids(token) == expected_id
