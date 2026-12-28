# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The /v1/realtime handler of Sophon-Realtime v2 is chosen at startup, and other models import nothing of it."""

import sys
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai.api_server import _sophon_realtime_v2_handler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CONNECTION = "vllm_omni.model_executor.models.sophon_realtime_v2.connection"


def chat_of(arch: str, custom: dict | None = None) -> SimpleNamespace:
    stage = SimpleNamespace(stage_pipeline_config=SimpleNamespace(model_arch=arch))
    session_config = SimpleNamespace(model_custom_options=custom or {})
    return SimpleNamespace(engine_client=SimpleNamespace(stage_configs=[stage], duplex_session_config=session_config))


def test_another_model_gets_no_handler_and_imports_nothing_of_sophon(monkeypatch) -> None:
    # With the module unimportable, choosing the handler of another model still works.
    monkeypatch.setitem(sys.modules, CONNECTION, None)
    assert _sophon_realtime_v2_handler(chat_of("Qwen3OmniMoeThinkerForConditionalGeneration")) is None
    assert _sophon_realtime_v2_handler(None) is None
    assert _sophon_realtime_v2_handler(SimpleNamespace(engine_client=SimpleNamespace(stage_configs=[]))) is None


def test_a_sophon_server_gets_its_handler_and_a_wrong_option_stops_startup() -> None:
    chosen = _sophon_realtime_v2_handler(chat_of("DuplexJevVision35ForConditionalGeneration"))
    assert chosen is not None and chosen.__name__ == "SophonRealtimeV2Connection"
    with pytest.raises(ValueError):
        _sophon_realtime_v2_handler(chat_of("DuplexJevVision35ForConditionalGeneration", {"turn_threshold": [0.7]}))
