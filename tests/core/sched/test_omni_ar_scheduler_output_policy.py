# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.core.sched.omni_ar_scheduler import _should_emit_engine_output
from vllm_omni.distributed.omni_connectors.utils.config import stage_receives_chunks

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("async_chunk", "final_output", "stopped", "has_control", "expected"),
    [
        (True, False, False, False, False),  # async suppresses data
        (True, False, True, False, True),  # stopped always emits
        (True, False, False, True, True),  # control-only still emits
    ],
)
def test_async_chunk_intermediate_stage_emits_only_control_outputs(
    async_chunk: bool,
    final_output: bool,
    stopped: bool,
    has_control: bool,
    expected: bool,
) -> None:
    model_config = SimpleNamespace(
        async_chunk=async_chunk,
        final_output=final_output,
    )

    assert (
        _should_emit_engine_output(
            model_config,
            stopped=stopped,
            has_control=has_control,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("role", "stage_id", "expected"),
    [
        ("none", 0, True),  # orchestrator-fed Stage-0 ASR keeps emitting tokens
        ("none", 1, True),  # orchestrator-fed intermediate stage keeps emitting
        ("sender", 2, False),  # connector-fed Talker suppresses per-step IPC
    ],
)
def test_async_chunk_orchestrator_only_stage_still_emits_tokens(
    role: str,
    stage_id: int,
    expected: bool,
) -> None:
    model_config = SimpleNamespace(
        stage_id=stage_id,
        async_chunk=True,
        final_output=False,
        use_v2_model_runner=True,
        stage_connector_config={"extra": {"role": role}},
    )

    assert _should_emit_engine_output(model_config, stopped=False, has_control=False) is expected


def test_async_chunk_receiver_with_downstream_producer_keeps_receiving() -> None:
    model_config = SimpleNamespace(
        stage_id=1,
        async_chunk=True,
        final_output=False,
        stage_connector_config={"extra": {"role": "receiver"}},
        custom_process_next_stage_input_func=None,
    )
    assert _should_emit_engine_output(model_config, stopped=False, has_control=False)

    model_config.custom_process_next_stage_input_func = "pipeline.send_chunk"
    assert stage_receives_chunks(model_config)
    assert not _should_emit_engine_output(model_config, stopped=False, has_control=False)
    assert _should_emit_engine_output(model_config, stopped=True, has_control=False)
    assert _should_emit_engine_output(model_config, stopped=False, has_control=True)

    model_config.final_output = True
    assert _should_emit_engine_output(model_config, stopped=False, has_control=False)
