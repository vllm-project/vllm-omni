# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session ``top_p`` / ``top_k`` reach every duplex model that reads ``temperature``."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from vllm.sampling_params import SamplingParams

from tests.engine.duplex.test_session_runner import close_harness, open_harness, types
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexConfigError, DuplexSessionConfig, ResponseCreateOptions
from vllm_omni.model_executor.models.joyai_vl_interaction.duplex.plugin import JoyAIDuplexPlugin
from vllm_omni.model_executor.models.joyai_vl_interaction.pipeline import JOYAI_VL_INTERACTION_PIPELINE
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import (
    MiniCPMO45DuplexPlugin,
    _apply_default_scheduler_policy,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin
from vllm_omni.model_executor.models.sage_interaction.duplex.plugin import SageInteractionDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

YAML_STAGE0 = SamplingParams(temperature=0.9, top_p=0.5, top_k=7)
Stage0Reader = Callable[[DuplexSessionConfig], tuple[float | None, float | None, int]]


def _minicpmo_family_stage0(plugin_cls: type[MiniCPMO45DuplexPlugin]) -> Stage0Reader:
    def read(config: DuplexSessionConfig) -> tuple[float | None, float | None, int]:
        runtime: dict[str, object] = {}
        _apply_default_scheduler_policy(runtime, config=config, tokenizer=None)
        (params,) = plugin_cls(lambda *args, **kwargs: None).configure_sampling_params(
            runtime_config=runtime, defaults=(YAML_STAGE0,)
        )
        return params.temperature, params.top_p, params.top_k

    return read


def _qwen_stage0(config: DuplexSessionConfig) -> tuple[float | None, float | None, int]:
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    runtime = plugin.runtime_config_for_update(config, {})
    (params,) = plugin.configure_sampling_params(runtime_config=runtime, defaults=(YAML_STAGE0,))
    return params.temperature, params.top_p, params.top_k


def _joyai_stage0(config: DuplexSessionConfig) -> tuple[float | None, float | None, int]:
    plugin = JoyAIDuplexPlugin(lambda *args: "")
    plugin.configure_pipeline(JOYAI_VL_INTERACTION_PIPELINE)
    runtime = plugin.runtime_config_for_update(config, {})
    configured = plugin.configure_sampling_params(
        runtime_config=runtime, defaults=(YAML_STAGE0, SamplingParams(), SamplingParams())
    )
    return configured[0].temperature, configured[0].top_p, configured[0].top_k


STAGE0_READERS = {
    "minicpmo_4_5": (_minicpmo_family_stage0(MiniCPMO45DuplexPlugin), (0.7, 0.8, 20)),
    "sage_interaction": (_minicpmo_family_stage0(SageInteractionDuplexPlugin), (0.7, 0.8, 20)),
    "qwen3_omni": (_qwen_stage0, (0.9, 0.5, 7)),
    "joyai_vl_interaction": (_joyai_stage0, (0.9, 0.5, 7)),
}


def test_omitted_knobs_default_to_none_and_echo_none() -> None:
    config = DuplexSessionConfig.from_realtime({"temperature": 1.2})
    assert config.top_p is None
    assert config.top_k is None
    assert config.as_dict()["top_p"] is None
    assert config.as_dict()["top_k"] is None


def test_from_realtime_accepts_the_knobs() -> None:
    config = DuplexSessionConfig.from_realtime({"top_p": 1, "top_k": 100})
    assert config.top_p == 1.0
    assert config.top_k == 100
    assert config.as_dict()["top_p"] == 1.0
    assert config.as_dict()["top_k"] == 100


def test_an_explicit_null_keeps_the_model_default() -> None:
    config = DuplexSessionConfig.from_realtime({"top_p": None, "top_k": None})
    assert config.top_p is None
    assert config.top_k is None


@pytest.mark.parametrize("value", [0, -0.1, 1.5, "0.9", True, float("nan")], ids=repr)
def test_top_p_outside_the_unit_interval_is_rejected(value: object) -> None:
    with pytest.raises(DuplexConfigError) as exc_info:
        DuplexSessionConfig.from_realtime({"top_p": value})
    assert exc_info.value.code == "invalid_top_p"
    assert exc_info.value.param == "top_p"


@pytest.mark.parametrize("value", [0, -1, 2.5, "20", True], ids=repr)
def test_top_k_that_is_not_a_positive_integer_is_rejected(value: object) -> None:
    with pytest.raises(DuplexConfigError) as exc_info:
        DuplexSessionConfig.from_realtime({"top_k": value})
    assert exc_info.value.code == "invalid_top_k"
    assert exc_info.value.param == "top_k"


def test_update_changes_the_knobs_and_a_null_clears_them() -> None:
    config = DuplexSessionConfig.from_realtime({"top_p": 0.9, "top_k": 50})
    config.apply_realtime_update({"temperature": 0.3})
    assert (config.top_p, config.top_k) == (0.9, 50)
    config.apply_realtime_update({"top_p": 1.0, "top_k": 5})
    assert (config.top_p, config.top_k) == (1.0, 5)
    config.apply_realtime_update({"top_p": None, "top_k": None})
    assert (config.top_p, config.top_k) == (None, None)


@pytest.mark.parametrize(
    ("patch", "code"),
    [({"top_p": 0}, "invalid_top_p"), ({"top_k": -1}, "invalid_top_k"), ({"top_k": 1.5}, "invalid_top_k")],
)
def test_update_rejects_invalid_knobs(patch: dict[str, object], code: str) -> None:
    config = DuplexSessionConfig(top_p=0.9, top_k=50)
    with pytest.raises(DuplexConfigError) as exc_info:
        config.apply_realtime_update(patch)
    assert exc_info.value.code == code
    assert (config.top_p, config.top_k) == (0.9, 50)


@pytest.mark.parametrize("field_name", ["top_p", "top_k"])
def test_response_create_refuses_the_session_scoped_knobs(field_name: str) -> None:
    with pytest.raises(DuplexConfigError) as exc_info:
        ResponseCreateOptions.from_realtime({field_name: 1})
    assert exc_info.value.code == "unsupported_native_response_options"


@pytest.mark.parametrize("plugin_id", sorted(STAGE0_READERS))
def test_omitted_knobs_keep_each_plugin_defaults(plugin_id: str) -> None:
    read, defaults = STAGE0_READERS[plugin_id]
    assert read(DuplexSessionConfig()) == defaults


@pytest.mark.parametrize("plugin_id", sorted(STAGE0_READERS))
def test_session_knobs_reach_each_plugin_stage0(plugin_id: str) -> None:
    read, _ = STAGE0_READERS[plugin_id]
    config = DuplexSessionConfig.from_realtime({"temperature": 1.2, "top_p": 1.0, "top_k": 100})
    assert read(config) == (1.2, 1.0, 100)


async def test_session_update_moves_the_knobs_into_the_live_sampler_and_the_echo() -> None:
    h = await open_harness()
    try:
        stage0 = h.session.runtime_config["duplex_stage_sampling_params"]["0"]
        assert (stage0["top_p"], stage0["top_k"]) == (0.8, 20)
        events = await h.run(commands.UpdateSession(patch={"top_p": 1.0, "top_k": 100}))
        assert types(events) == ["session.updated"]
        assert (events[0].session["top_p"], events[0].session["top_k"]) == (1.0, 100)
        assert (h.session.config.top_p, h.session.config.top_k) == (1.0, 100)
        stage0 = h.session.runtime_config["duplex_stage_sampling_params"]["0"]
        assert (stage0["top_p"], stage0["top_k"]) == (1.0, 100)
        events = await h.run(commands.UpdateSession(patch={"top_p": None, "top_k": None}))
        assert types(events) == ["session.updated"]
        stage0 = h.session.runtime_config["duplex_stage_sampling_params"]["0"]
        assert (stage0["top_p"], stage0["top_k"]) == (0.8, 20)
    finally:
        await close_harness(h)


def test_apply_realtime_update_validates_both_knobs_before_applying_either() -> None:
    config = DuplexSessionConfig.from_event({})
    with pytest.raises(DuplexConfigError, match="top_k") as exc_info:
        config.apply_realtime_update({"top_p": 0.5, "top_k": 0})
    assert exc_info.value.code == "invalid_top_k"
    assert (config.top_p, config.top_k) == (None, None)
    config.apply_realtime_update({"top_p": 0.5, "top_k": 50})
    assert (config.top_p, config.top_k) == (0.5, 50)


async def test_session_update_with_an_invalid_knob_is_an_error_and_changes_nothing() -> None:
    h = await open_harness()
    try:
        events = await h.run(commands.UpdateSession(patch={"top_p": 0.0, "top_k": 100}, event_id="evt-top-p"))
        assert types(events) == ["error"]
        assert events[0].code == "invalid_top_p"
        assert events[0].related_event_id == "evt-top-p"
        events = await h.run(commands.UpdateSession(patch={"top_k": 0}, event_id="evt-top-k"))
        assert types(events) == ["error"]
        assert events[0].code == "invalid_top_k"
        assert (h.session.config.top_p, h.session.config.top_k) == (None, None)
        stage0 = h.session.runtime_config["duplex_stage_sampling_params"]["0"]
        assert (stage0["top_p"], stage0["top_k"]) == (0.8, 20)
    finally:
        await close_harness(h)
