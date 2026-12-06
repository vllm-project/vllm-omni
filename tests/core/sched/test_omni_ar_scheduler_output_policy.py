# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.core.sched.omni_ar_scheduler import _should_emit_engine_output

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("async_chunk", "final_output", "use_v2", "stopped", "has_control", "expected"),
    [
        (True, False, True, False, False, False),  # async+v2 suppresses data
        (True, False, False, False, False, True),  # v1 continues to emit
        (True, False, True, True, False, True),  # stopped always emits
        (True, False, True, False, True, True),  # control-only still emits
    ],
)
def test_async_chunk_intermediate_stage_emits_only_control_outputs(
    async_chunk: bool,
    final_output: bool,
    use_v2: bool,
    stopped: bool,
    has_control: bool,
    expected: bool,
) -> None:
    model_config = SimpleNamespace(
        async_chunk=async_chunk,
        final_output=final_output,
        use_v2_model_runner=use_v2,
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
    ("stage_id", "connector_extra", "expected"),
    [
        (0, None, True),  # orchestrator-fed stage-0 (e.g. ASR) keeps emitting tokens
        (1, {"role": "none"}, True),  # explicit non-sender stage keeps emitting
        (1, {"role": "sender"}, False),  # connector sender still suppresses
        (2, None, False),  # legacy non-zero stage keeps IPC suppression
    ],
)
def test_async_chunk_orchestrator_fed_stage_keeps_emitting_tokens(
    stage_id: int,
    connector_extra: dict | None,
    expected: bool,
) -> None:
    model_config = SimpleNamespace(
        async_chunk=True,
        final_output=False,
        use_v2_model_runner=True,
        stage_id=stage_id,
        stage_connector_config={"extra": connector_extra} if connector_extra else None,
    )

    assert _should_emit_engine_output(model_config, stopped=False, has_control=False) is expected
