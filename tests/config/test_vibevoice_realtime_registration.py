# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys

import pytest

from vllm_omni.engine.arg_utils import _register_omni_hf_configs

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_missing_vibevoice_source_does_not_block_omni_config_registration(monkeypatch):
    monkeypatch.delenv("VIBEVOICE_SOURCE", raising=False)
    monkeypatch.setitem(sys.modules, "vibevoice", None)

    _register_omni_hf_configs()
