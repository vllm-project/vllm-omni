# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract checks for the comparison image's patched SGLang environment."""

import inspect
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# The benchmark client environment deliberately does not install SGLang.
pytest.importorskip("sglang_omni")


def test_comparison_deployment_resolves_with_installed_sglang() -> None:
    from sglang_omni.config import build_stage_placement_plan
    from sglang_omni.config.manager import ConfigManager
    from sglang_omni.config.runtime import resolve_stage_typed_kwargs

    config_path = Path(__file__).parents[1] / "deploy" / "sgl_qwen3_omni.yaml"
    config = ConfigManager.from_file(str(config_path)).config
    plan = build_stage_placement_plan(config)
    assert set(plan.gpus) == {0, 1}
    assert plan.stages["thinker"].gpu_ids == (0,)
    assert plan.stages["talker_ar"].gpu_ids == (1,)
    assert plan.stages["code2wav"].gpu_ids == (1,)
    talker = resolve_stage_typed_kwargs(config.stage_named("talker_ar"))
    code2wav = resolve_stage_typed_kwargs(config.stage_named("code2wav"))
    thinker = resolve_stage_typed_kwargs(config.stage_named("thinker"))
    # Omitted YAML keys keep SGLang-Omni 137eaa97 speech defaults: talker
    # coalesce 0/10/10 from the pipeline factory, and code2wav 0/10/25 from
    # the scheduler signature (those keys stay unset here).
    assert talker["codec_coalesce_first_frames"] == 0
    assert talker["codec_coalesce_early_frames"] == 10
    assert talker["codec_coalesce_frames"] == 10
    assert "initial_codec_chunk_frames" not in code2wav
    assert "stream_chunk_size" not in code2wav
    assert "left_context_size" not in code2wav
    assert talker.get("server_args_overrides", {}).get("disable_radix_cache") is not True
    assert thinker.get("server_args_overrides", {}).get("disable_radix_cache") is not True


@pytest.mark.parametrize("ignore_eos", [None, False, True])
def test_chat_ignore_eos_reaches_thinker_sampler(ignore_eos: bool | None) -> None:
    import torch
    from sglang_omni.client.client import build_params
    from sglang_omni.models.qwen3_omni.payload_types import Qwen3OmniPipelineState
    from sglang_omni.models.qwen3_omni.request_builders import build_sglang_thinker_request
    from sglang_omni.serve.openai_api import build_chat_generate_request
    from sglang_omni.serve.protocol import ChatCompletionRequest

    body = {
        "messages": [{"role": "user", "content": "Read this aloud."}],
        "modalities": ["text", "audio"],
        "max_tokens": 100,
        "temperature": 0.0,
    }
    if ignore_eos is not None:
        body["ignore_eos"] = ignore_eos
    request = build_chat_generate_request(ChatCompletionRequest.model_validate(body))
    params = build_params(request)
    assert params["ignore_eos"] is (ignore_eos is True)
    state = Qwen3OmniPipelineState(
        prompt={
            "prompt_text": "Read this aloud.",
            "input_ids": torch.tensor([1, 2, 3]),
            "attention_mask": torch.ones(3),
        }
    )
    # Newer upstream separates spoken/text request budgets; historical manual
    # comparison images still expose the earlier request-builder signature.
    speech_args = {"speaks": True} if "speaks" in inspect.signature(build_sglang_thinker_request).parameters else {}
    thinker = build_sglang_thinker_request(
        state, params=params, tokenizer=None, vocab_size=256, capture_prompt_hidden_states=False, **speech_args
    )
    assert thinker.req.sampling_params.ignore_eos is (ignore_eos is True)
    assert thinker.req.sampling_params.max_new_tokens == 100
