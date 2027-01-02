# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A pipeline that serves /v1/realtime itself names its handler; serving chooses it at startup and imports nothing
of a model whose pipeline names none."""

import sys
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai.api_server import _pipeline_realtime_handler
from vllm_omni.model_executor.models.sophon_realtime_v2.pipeline import SOPHON_REALTIME_V2_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CONNECTION = "vllm_omni.model_executor.models.sophon_realtime_v2.connection"


def chat_of(pipeline, stages: int = 3, custom: dict | None = None) -> SimpleNamespace:
    session_config = SimpleNamespace(model_custom_options=custom or {})
    engine_client = SimpleNamespace(
        engine=SimpleNamespace(pipeline_config=pipeline),
        stage_configs=[SimpleNamespace()] * stages,
        duplex_session_config=session_config,
    )
    return SimpleNamespace(engine_client=engine_client)


def test_a_pipeline_that_names_no_handler_gets_none_and_imports_nothing_of_sophon(monkeypatch) -> None:
    # With the module unimportable, choosing the handler of another pipeline still works.
    monkeypatch.setitem(sys.modules, CONNECTION, None)
    other = SimpleNamespace(realtime_handler=None, model_arch="DuplexJevVision35ForConditionalGeneration")
    assert _pipeline_realtime_handler(chat_of(other)) is None
    assert _pipeline_realtime_handler(chat_of(None)) is None
    assert _pipeline_realtime_handler(None) is None


def test_the_sophon_pipeline_gets_its_handler_and_a_wrong_deployment_stops_startup() -> None:
    assert SOPHON_REALTIME_V2_PIPELINE.realtime_handler == f"{CONNECTION}:handler"
    chosen = _pipeline_realtime_handler(chat_of(SOPHON_REALTIME_V2_PIPELINE))
    assert chosen is not None and chosen.__name__ == "SophonRealtimeV2Connection"
    with pytest.raises(ValueError):
        _pipeline_realtime_handler(chat_of(SOPHON_REALTIME_V2_PIPELINE, custom={"turn_threshold": [0.7]}))
    # The thinker alone, without the talker stage, is not this server.
    with pytest.raises(ValueError, match="talker"):
        _pipeline_realtime_handler(chat_of(SOPHON_REALTIME_V2_PIPELINE, stages=1))
