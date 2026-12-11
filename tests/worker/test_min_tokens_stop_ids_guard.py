# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Guard against out-of-vocabulary stop ids in min-tokens masking (#4962).

vLLM's input processor folds the stage tokenizer's EOS id into
``SamplingParams.all_stop_token_ids``. For AR stages whose lm_head is
narrower than the tokenizer vocabulary (codec talkers such as Qwen3-TTS:
3072 logits vs text EOS 151645), any ``min_tokens >= 1`` makes
``MinTokensLogitsProcessor`` write ``-inf`` at an out-of-range index and
the engine dies with a CUDA device-side assert.
"""

from __future__ import annotations

import pytest
from vllm import SamplingParams

from vllm_omni.worker.sampling_utils import sanitize_sampling_params_min_tokens_stop_ids

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TALKER_VOCAB = 3072
CODEC_EOS = 2150
TEXT_EOS = 151645


def test_sampling_params_guard_filters_only_unreachable_min_tokens_ids():
    params = SamplingParams(min_tokens=2, stop_token_ids=[CODEC_EOS])
    params.update_from_generation_config({}, TEXT_EOS)

    sanitize_sampling_params_min_tokens_stop_ids(params, TALKER_VOCAB)

    assert params.all_stop_token_ids == {CODEC_EOS}
    assert params.stop_token_ids == [CODEC_EOS]
    assert params.eos_token_id == TEXT_EOS
