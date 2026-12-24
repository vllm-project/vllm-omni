# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared MiniCPM-o 4.5 online cold-start parameters and prompt helpers."""

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path

import pytest
from vllm.logger import DEFAULT_LOGGING_CONFIG

from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path, modify_stage_config

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

_MODEL = "openbmb/MiniCPM-o-4_5"
_NATIVE_CHAT_TEMPLATE = (
    Path(__file__).resolve().parents[4] / "vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja"
)
_CI_DEPLOY = modify_stage_config(
    get_deploy_config_path("minicpmo_4_5.yaml"),
    updates={
        "stages": {
            0: {"default_sampling_params.max_tokens": 64},
            1: {
                "default_sampling_params.max_tokens": 1024,
                # Content-consistency assertions must not depend on a random
                # codec trajectory: different valid TTS samples can append an
                # audible tail even when Thinker text is identical.
                "default_sampling_params.temperature": 0.0,
            },
        },
    },
)

_PROMPT_LOG_TEMP_DIR = tempfile.TemporaryDirectory(prefix="minicpmo45-prompt-selection-")
_PROMPT_SELECTION_LOG = Path(_PROMPT_LOG_TEMP_DIR.name) / "prompt-selection.log"
_PROMPT_LOGGING_CONFIG_PATH = Path(_PROMPT_LOG_TEMP_DIR.name) / "logging.json"
_PROMPT_LOGGING_CONFIG = deepcopy(DEFAULT_LOGGING_CONFIG)
_PROMPT_LOGGING_CONFIG["handlers"]["minicpmo_prompt_selection"] = {
    "class": "logging.FileHandler",
    "filename": str(_PROMPT_SELECTION_LOG),
    "formatter": "vllm",
    "level": "DEBUG",
}
_PROMPT_LOGGING_CONFIG["loggers"]["vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav"] = {
    "handlers": ["minicpmo_prompt_selection"],
    "level": "DEBUG",
    "propagate": True,
}
# The Talker logs once when it verifies draft codes.
_PROMPT_LOGGING_CONFIG["loggers"]["vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts"] = {
    "handlers": ["minicpmo_prompt_selection"],
    "level": "DEBUG",
    "propagate": True,
}
_PROMPT_LOGGING_CONFIG_PATH.write_text(json.dumps(_PROMPT_LOGGING_CONFIG), encoding="utf-8")

TEST_PARAMS = [
    pytest.param(
        OmniServerParams(
            model=_MODEL,
            stage_config_path=_CI_DEPLOY,
            use_stage_cli=False,
            server_args=[
                "--trust-remote-code",
                "--async-chunk",
                "--chat-template",
                str(_NATIVE_CHAT_TEMPLATE),
                "--chat-template-content-format",
                "openai",
            ],
            env_dict={
                "VLLM_CONFIGURE_LOGGING": "1",
                "VLLM_LOGGING_CONFIG_PATH": str(_PROMPT_LOGGING_CONFIG_PATH),
            },
        ),
        id="async_chunk",
    ),
]

TURN_TEST_PARAMS = [
    pytest.param(
        OmniServerParams(
            model=_MODEL,
            stage_config_path=modify_stage_config(
                _CI_DEPLOY,
                updates={
                    "session_mode": "turn",
                    # This smoke test uses the single-frame Talker.
                    "platforms.npu.stages.1.default_sampling_params.stop_token_ids": [],
                    "platforms.cuda.stages.1.default_sampling_params.stop_token_ids": [],
                },
                deletes={
                    "platforms.npu.stages.1.speculative_config": None,
                    "platforms.cuda.stages.1.speculative_config": None,
                },
            ),
            use_stage_cli=False,
            server_args=[
                "--trust-remote-code",
                "--async-chunk",
                "--chat-template",
                str(_NATIVE_CHAT_TEMPLATE),
                "--chat-template-content-format",
                "openai",
            ],
        ),
        id="turn_async_chunk",
    ),
]


# Talker DSpark draft, a test checkpoint only (its model card states no license).
# It keeps the DSpark fields under ``dflash_config`` and ships no codec embedding
# or head, so ``minicpmo_talker_draft`` writes a loadable copy before the server starts.
_TALKER_DRAFT = "Qun1023/MiniCPM-o-4_5-talker-DSpark"
_TALKER_DRAFT_REVISION = "0457ffd6980c2d1f19ebd3f1775f49764fa821af"
_TALKER_DRAFT_DIR = Path(_PROMPT_LOG_TEMP_DIR.name) / "talker-draft"
_TALKER_DRAFT_TOP_LEVEL_FIELDS = (
    "markov_rank",
    "markov_head_type",
    "enable_confidence_head",
    "confidence_head_with_markov",
    "confidence_head_alpha",
    "mask_token_id",
    "target_layer_ids",
)
_TALKER_DSPARK_UPDATES = {
    "async_scheduling": True,
    "default_sampling_params.stop_token_ids": [],
    "speculative_config": {
        "method": "dspark",
        "model": str(_TALKER_DRAFT_DIR),
        "num_speculative_tokens": 7,
        "draft_sample_method": "probabilistic",
    },
}
TALKER_DSPARK_PARAMS = [
    pytest.param(
        OmniServerParams(
            model=_MODEL,
            stage_config_path=modify_stage_config(
                get_deploy_config_path("minicpmo_4_5_turn.yaml"),
                updates={
                    # Stage 1 is the Talker. ROCm has no Talker overlay, so it reads the draft
                    # from the shared stage. The CUDA overlay sets ngram and wins over the
                    # shared stage, so the draft goes there too.
                    "stages": {
                        0: {"default_sampling_params.max_tokens": 64},
                        1: _TALKER_DSPARK_UPDATES,
                    },
                    **{f"platforms.cuda.stages.1.{key}": value for key, value in _TALKER_DSPARK_UPDATES.items()},
                },
            ),
            use_stage_cli=False,
            server_args=[
                "--trust-remote-code",
                "--chat-template",
                str(_NATIVE_CHAT_TEMPLATE),
                "--chat-template-content-format",
                "openai",
            ],
            env_dict={
                "VLLM_CONFIGURE_LOGGING": "1",
                "VLLM_LOGGING_CONFIG_PATH": str(_PROMPT_LOGGING_CONFIG_PATH),
            },
        ),
        id="turn_talker_dspark",
    ),
]


def _repo_file(repo: str, filename: str, revision: str | None = None) -> Path:
    """A file of ``repo`` from the ``MODEL_PREFIX`` mirror when it has one, else the Hub."""
    from huggingface_hub import hf_hub_download

    from tests.helpers.runtime import get_model_prefix

    local = Path(get_model_prefix() + repo) / filename
    if get_model_prefix() and local.exists():
        return local
    return Path(hf_hub_download(repo, filename, revision=revision))


@pytest.fixture(scope="session")
def minicpmo_talker_draft() -> Path:
    """Write a copy of the Talker draft that vLLM can load, before its server starts.

    Qwen3DSparkModel reads the DSpark fields from the top level of the config.
    The Talker stage reports the text vocabulary, so vLLM does not share the
    Talker's codec embedding and head with this draft: they are added here.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    if (_TALKER_DRAFT_DIR / "model.safetensors").exists():
        return _TALKER_DRAFT_DIR
    config = json.loads(_repo_file(_TALKER_DRAFT, "config.json", _TALKER_DRAFT_REVISION).read_text())
    for key in _TALKER_DRAFT_TOP_LEVEL_FIELDS:
        config.setdefault(key, config["dflash_config"][key])
    weights = load_file(_repo_file(_TALKER_DRAFT, "model.safetensors", _TALKER_DRAFT_REVISION))

    weight_map = json.loads(_repo_file(_MODEL, "model.safetensors.index.json").read_text())["weight_map"]
    embed, head_g, head_v = (
        "tts.emb_code.0.weight",
        "tts.head_code.0.parametrizations.weight.original0",
        "tts.head_code.0.parametrizations.weight.original1",
    )
    talker = {}
    for name in (embed, head_g, head_v):
        with safe_open(_repo_file(_MODEL, weight_map[name]), framework="pt") as f:
            talker[name] = f.get_tensor(name)
    weights["embed_tokens.weight"] = talker[embed].to(torch.bfloat16).contiguous()
    # The head is weight-normed (dim 0); restore it as the Talker does at load.
    head = torch._weight_norm(talker[head_v], talker[head_g], dim=0)
    weights["lm_head.weight"] = head.to(torch.bfloat16).contiguous()

    _TALKER_DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    (_TALKER_DRAFT_DIR / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, _TALKER_DRAFT_DIR / "model.safetensors", metadata={"format": "pt"})
    return _TALKER_DRAFT_DIR


def get_system_prompt():
    return {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": (
                    "You are MiniCPM-o 4.5, a virtual human capable of perceiving "
                    "auditory and visual inputs, as well as generating text and speech."
                ),
            }
        ],
    }


def get_prompt(prompt_type: str = "text_only") -> str:
    prompts = {
        "text_only": "What is the capital of China? Answer in 20 words.",
        "mix": "What is recited in the audio? What is in this image? Describe the video briefly.",
        "text_image": "What color are the squares in this image?",
    }
    return prompts.get(prompt_type, prompts["text_only"])


def get_max_batch_size(size_type="few"):
    batch_sizes = {"few": 5, "medium": 100, "large": 256}
    return batch_sizes.get(size_type, 5)


# Close <think> and emit <|tts_bos|> so Talker speaks the answer, not reasoning.
_TTS_EXTRA_BODY = {
    "chat_template_kwargs": {
        "use_tts_template": True,
        "enable_thinking": False,
    }
}


def prompt_selection_log_offset() -> int:
    return _PROMPT_SELECTION_LOG.stat().st_size if _PROMPT_SELECTION_LOG.exists() else 0


def read_prompt_selection_log(offset: int) -> str:
    if not _PROMPT_SELECTION_LOG.exists():
        return ""
    with open(_PROMPT_SELECTION_LOG, "rb") as log_file:
        log_file.seek(offset)
        return log_file.read().decode("utf-8")


TTS_EXTRA_BODY = _TTS_EXTRA_BODY
