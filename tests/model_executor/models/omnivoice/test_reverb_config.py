# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reverb-TTS checkpoint config: a malformed ``reverb`` section names the field it rejects."""

import re

import pytest

from vllm_omni.transformers_utils.configs.omnivoice import ReverbConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("reverb", "field"),
    [
        (["prefix_blocking"], "reverb"),
        ({"prefix_blocking": True}, "reverb.prefix_blocking"),
        ({"prefix_blocking": {"enabled": True}, "architecture": 8}, "reverb.architecture"),
    ],
)
def test_reverb_config_rejects_malformed_sections(reverb, field):
    with pytest.raises(ValueError, match=f"section {re.escape(field)} must be a mapping"):
        ReverbConfig(reverb=reverb)
