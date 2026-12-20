# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Omni stage batches for the native scheduler integration tests."""

from vllm.v1.engine import FinishReason

from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs


def terminal_batch(reason: FinishReason, *request_ids: str) -> OmniEngineCoreOutputs:
    return OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id=request_id,
                new_token_ids=[],
                finish_reason=reason,
                stop_reason=f"{request_id} failed" if reason == FinishReason.ERROR else None,
            )
            for request_id in request_ids
        ],
        timestamp=1.0,
        finished_requests=set(request_ids),
    )
