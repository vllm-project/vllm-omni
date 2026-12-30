# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tiny Omni models for the shared model_tests fixture."""

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

_MINICPMO = "openbmb/MiniCPM-o-4_5"


class OmniModelTestOpts(NamedTuple):
    model: str
    builder: Callable[[], str]


def build_tiny_minicpmo() -> str:
    """Keep the tokenizer and Token2wav assets, but never fetch the LM weight shards."""
    from tests.helpers.runtime import get_model_prefix
    from vllm_omni.transformers_utils.repo_utils import hf_api

    source = Path(get_model_prefix() + _MINICPMO)
    if not source.is_dir():
        source = Path(
            hf_api().snapshot_download(
                _MINICPMO,
                allow_patterns=["*.json", "*.py", "*.txt", "*.jinja", "assets/HT_ref_audio.wav", "assets/token2wav/*"],
            )
        )

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    # Keep both sides of the Thinker -> Talker projection in sync. The encoder
    # widths, special token ids and codec vocabulary still match the processor.
    config.update(
        hidden_size=512,
        intermediate_size=1536,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        max_window_layers=2,
    )
    config["tts_config"].update(num_hidden_layers=2, llm_dim=512, llm_hidden_size=512)
    config["vision_config"]["num_hidden_layers"] = 2
    config["audio_config"].update(encoder_layers=2, num_hidden_layers=2)

    # The fixture owns only this directory. Never rewrite or clean up the mirror.
    # OmniRunner selects the multimodal prompt placeholders by model name.
    target = Path(tempfile.mkdtemp(prefix="tiny-MiniCPM-o-4_5-"))
    for path in source.iterdir():
        if path.name == "config.json" or path.name.endswith(".index.json"):
            continue
        if path.name == "assets" or path.suffix in {".json", ".py", ".txt", ".jinja"}:
            (target / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
    (target / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(target)


OMNI_TEST_SETTINGS = {"MiniCPMO4_5": OmniModelTestOpts(_MINICPMO, build_tiny_minicpmo)}
