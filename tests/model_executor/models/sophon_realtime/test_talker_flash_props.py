# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The Flash talker asks for output token ids through a read-only property, as its Qwen3-TTS parent defines it."""

import pytest

from vllm_omni.model_executor.models.sophon_realtime.talker_flash import SophonFlashTalker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_flash_talker_always_asks_for_output_token_ids():
    talker = object.__new__(SophonFlashTalker)
    assert talker.logitsprocs_need_output_token_ids is True
