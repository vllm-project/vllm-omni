# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Video polling client diagnostics."""

import pytest

from tests.helpers import client as client_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_video_poll_reports_failure_details_from_successful_status_response(monkeypatch):
    response = client_module.requests.Response()
    response.status_code = 200
    response._content = b'{"status":"failed","error":{"code":500,"message":"worker crashed"}}'
    monkeypatch.setattr(client_module.requests, "get", lambda *_args, **_kwargs: response)

    client = object.__new__(client_module.OnlineOmniClient)
    client.base_url = "http://localhost:8000"

    with pytest.raises(RuntimeError, match="Job failed: worker crashed"):
        client._wait_until_video_completed("video-123")
