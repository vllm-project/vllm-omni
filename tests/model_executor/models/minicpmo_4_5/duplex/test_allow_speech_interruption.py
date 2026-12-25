# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The ``allow_speech_interruption`` session opt-in: speech-gated listen yielding.

A session asks for it through the bare ``extra_body`` key; the plugin maps it to
the server-owned ``duplex_keep_listen_on_speech`` runtime key, which Stage 0
reads once at session creation. The default (absent or ``false``) keeps stock
MiniCPM-o 4.5: an open turn rewrites a sampled ``<|listen|>`` to ``tts_bos``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import plugin as module
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import (
    MiniCPMO45ClientRuntimeConfigError,
    MiniCPMO45DuplexPlugin,
    _allow_speech_interruption,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45Stage0SessionState,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_TOKENIZER = SimpleNamespace(
    all_special_ids=[90],
    unk_token_id=-1,
    eos_token_id=99,
    encode=lambda text, add_special_tokens=False: [ord(char) for char in text],
    convert_tokens_to_ids=lambda token: {"<|listen|>": 91}.get(token, -1),
)


def _config(**extra_body: object) -> DuplexSessionConfig:
    return DuplexSessionConfig(modalities=("text",), extra_body=extra_body)


# A runtime config as ``prepare_runtime_config`` leaves it for a session without listen knobs.
_CREATED = {"duplex_listen_prob_scale": 1.0, "duplex_listen_top_k": 0, "duplex_keep_listen_on_speech": False}


@pytest.mark.parametrize(
    ("extra_body", "expected"),
    [
        (None, False),
        ({}, False),
        ({"allow_speech_interruption": None}, False),
        ({"allow_speech_interruption": False}, False),
        ({"allow_speech_interruption": True}, True),
    ],
)
def test_opt_in_parses_only_booleans(extra_body, expected):
    assert _allow_speech_interruption(extra_body) is expected


@pytest.mark.parametrize("value", [1, 0, 1.0, "true", "false", [True]])
def test_non_boolean_opt_in_is_rejected_at_session_creation(value):
    with pytest.raises(MiniCPMO45ClientRuntimeConfigError) as exc:
        _allow_speech_interruption({"allow_speech_interruption": value})
    assert exc.value.code == "invalid_allow_speech_interruption"


@pytest.mark.parametrize(
    ("extra_body", "expected"),
    [({}, False), ({"allow_speech_interruption": False}, False), ({"allow_speech_interruption": True}, True)],
)
async def test_prepare_runtime_config_writes_the_internal_key(monkeypatch, extra_body, expected):
    monkeypatch.setattr(module, "_load_tokenizer", lambda config: _TOKENIZER)
    runtime = await MiniCPMO45DuplexPlugin(lambda *args: None).prepare_runtime_config(
        _config(**extra_body), model_config=None
    )
    assert runtime["duplex_keep_listen_on_speech"] is expected


async def test_prepare_runtime_config_attaches_fast_tokenizer_on_full_pipeline(monkeypatch):
    backend = Tokenizer(models.WordLevel({"a": 0}, unk_token="a"))
    monkeypatch.setattr(module, "_load_tokenizer", lambda config: SimpleNamespace(backend_tokenizer=backend))
    plugin = MiniCPMO45DuplexPlugin(lambda *args: None)
    assert plugin.data_plane.thinker_only is False
    await plugin.prepare_runtime_config(_config(), model_config=None)
    assert plugin.data_plane.tokenizer is backend


def test_internal_key_is_server_owned():
    with pytest.raises(MiniCPMO45ClientRuntimeConfigError):
        MiniCPMO45DuplexPlugin(lambda *args: None).validate_client_extra_body({"duplex_keep_listen_on_speech": True})


def test_session_update_accepts_an_identical_resend():
    plugin = MiniCPMO45DuplexPlugin(lambda *args: None)
    kept = plugin.runtime_config_for_update(
        _config(allow_speech_interruption=True), {**_CREATED, "duplex_keep_listen_on_speech": True}
    )
    assert kept["duplex_keep_listen_on_speech"] is True


@pytest.mark.parametrize(
    ("requested", "current_value"),
    [
        ({"allow_speech_interruption": False}, True),
        ({"allow_speech_interruption": True}, False),
        ({}, True),
    ],
)
def test_session_update_rejects_a_changed_opt_in(requested, current_value):
    # An absent key parses as false, like the listen knobs: an opted-in session cannot drop it either.
    plugin = MiniCPMO45DuplexPlugin(lambda *args: None)
    with pytest.raises(MiniCPMO45ClientRuntimeConfigError) as exc:
        plugin.runtime_config_for_update(
            _config(**requested), {**_CREATED, "duplex_keep_listen_on_speech": current_value}
        )
    assert exc.value.code == "allow_speech_interruption_update_unsupported"


@pytest.mark.parametrize(
    ("runtime_config", "expected"),
    [({}, False), ({"duplex_keep_listen_on_speech": False}, False), ({"duplex_keep_listen_on_speech": True}, True)],
)
def test_stage0_reads_the_opt_in_at_session_creation(runtime_config, expected):
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime.processor = runtime.tokenizer = runtime.thinker = None
    state = _MiniCPMO45Stage0SessionState(session_id="s0")
    runtime._prepare_session_context(state, {}, runtime_config=runtime_config)
    assert state.keep_listen_on_speech is expected
