# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
from test_policy_http import bridge as bridge


@pytest.fixture(autouse=True)
def worker_callback_origin(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_COSMOS3_ACTION_CALLBACK_BASE_URL", "http://127.0.0.1:8101")
