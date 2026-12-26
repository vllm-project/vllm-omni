# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from unittest.mock import Mock

import pytest
import requests

from tests.dfx.perf.scripts import check_sglang_qwen_replica2 as smoke

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def response(code: int, status: str) -> requests.Response:
    value = requests.Response()
    value.status_code = code
    value._content = ('{"status": "' + status + '"}').encode()
    return value


def test_waits_for_qwen_warmup_before_checking_replicas(monkeypatch):
    session = Mock(spec=requests.Session)
    session.get.side_effect = [requests.ConnectionError(), response(503, "starting"), response(200, "healthy")]
    monkeypatch.setattr(smoke.time, "sleep", lambda _: None)
    assert smoke.wait_for_health(session, "http://127.0.0.1:8000", 20) == {"status": "healthy"}
    assert session.get.call_count == 3


def test_unhealthy_server_fails_immediately():
    session = Mock(spec=requests.Session)
    session.get.return_value = response(503, "unhealthy")
    with pytest.raises(requests.HTTPError):
        smoke.wait_for_health(session, "http://127.0.0.1:8000", 20)
    session.get.assert_called_once()
