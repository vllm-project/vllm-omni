# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Chunk-step execution policy below the request/session runner."""

from collections.abc import Callable, MutableMapping

import torch

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator
from vllm_omni.diffusion.distributed.member_batch import ChunkStepPlan
from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput, StepRequestState


def _chunk_step_pending(
    request_id: str,
    states: MutableMapping[str, StepRequestState],
    output: BatchRunnerOutput,
) -> bool:
    """More steps of this request's current chunk remain after ``output``."""
    member = output.get_request_output(request_id)
    return member is not None and not member.finished and member.result is None and request_id in states


def get_chunk_consensus_world_group() -> GroupCoordinator | None:
    """Return the diffusion world group for host control-plane voting, or ``None`` for single-rank runs."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() <= 1:
        return None
    try:
        world_group = get_world_group()
    except AssertionError:
        return None
    return world_group if world_group.world_size > 1 and world_group.cpu_group is not None else None


def sync_chunk_step_decision(
    world_group: GroupCoordinator | None, *, local_proceed: bool, local_failed: bool
) -> tuple[bool, bool, bool]:
    """Agree across all world ranks on whether to proceed, stop, or fail over ``cpu_group``."""
    if world_group is None:
        return local_proceed, not local_proceed, local_failed
    flags = torch.tensor([local_proceed, not local_proceed, local_failed], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX, group=world_group.cpu_group)
    proceed, stop, failed = flags.tolist()
    return bool(proceed), bool(stop), bool(failed)


def _gather_peer_error(
    world_group: GroupCoordinator, *, local_failed: bool, member: RunnerOutput | None
) -> DiffusionOutput:
    """Collect the failing rank's error and client-error metadata onto every rank."""
    local_error = None
    if local_failed:
        assert member is not None and member.result is not None
        result = member.result
        local_error = (world_group.rank_in_group, result.error, result.error_status_code, result.error_type)
    gathered: list[tuple[int, str | None, int | None, str | None] | None] = [None] * world_group.world_size
    torch.distributed.all_gather_object(gathered, local_error, group=world_group.cpu_group)
    failed_rank, err_msg, status_code, error_type = next(error for error in gathered if error is not None)
    error = f"Stepwise chunk execution failed on rank {failed_rank}"
    return DiffusionOutput(
        error=f"{error}: {err_msg}" if err_msg else error, error_status_code=status_code, error_type=error_type
    )


def advance_chunk(
    request_id: str,
    states: MutableMapping[str, StepRequestState],
    output: BatchRunnerOutput,
    advance: Callable[[], BatchRunnerOutput],
    *,
    previous_step: int | None,
    release_request: Callable[[str], None] | None = None,
) -> BatchRunnerOutput:
    """Advance through the penultimate step, preserving the interaction boundary.

    The scheduler gets a fresh cycle before the final denoise step can decode
    and apply interactions. A model may finish early, fail, or drop its state;
    none of those cases may trigger another compute. The initial step has
    already executed and counts against the chunk's bounded compute budget.

    In multi-rank execution, every world rank votes over the CPU process group
    before each continuation step so a rank-local failure, budget exhaustion,
    or step divergence stops every rank before the next denoise collective,
    retires the request via ``release_request``, and propagates the error.
    """

    world_group = get_chunk_consensus_world_group()
    plan: ChunkStepPlan | None = None
    calls = 1
    while True:
        member = output.get_request_output(request_id)
        local_failed = member is not None and member.result is not None and member.result.error is not None
        local_continue = False
        if _chunk_step_pending(request_id, states, output):
            state = states[request_id]
            if plan is None and state.chunk_num_steps is not None:
                plan = ChunkStepPlan(state.chunk_index, state.chunk_num_steps)
            if plan is not None:
                step = state.step_in_chunk
                local_continue = not (0 < step == plan.num_slots - 1 and step != previous_step)
                if local_continue and calls >= plan.num_slots:
                    assert member is not None
                    member.result = DiffusionOutput(
                        error=f"Chunk did not complete within {plan.num_slots} denoise steps"
                    )
                    local_continue, local_failed = False, True

        any_continue, any_stop, any_failed = sync_chunk_step_decision(
            world_group, local_proceed=local_continue, local_failed=local_failed
        )
        if any_continue and not any_stop and not any_failed:
            previous_step = states[request_id].step_in_chunk
            calls += 1
            output = advance()
            continue
        if any_failed:
            error_output: DiffusionOutput | None = None
            if world_group is not None:
                error_output = _gather_peer_error(world_group, local_failed=local_failed, member=member)
            if local_failed:
                assert member is not None
                error_output = member.result
            assert error_output is not None
        elif any_continue and any_stop:
            error_output = DiffusionOutput(
                error=f"Stepwise chunk execution diverged across ranks for request {request_id}"
            )
        else:
            break

        if member is None:
            output = BatchRunnerOutput.from_list(
                [*output.runner_outputs, RunnerOutput(request_id=request_id, finished=True, result=error_output)]
            )
        else:
            member.finished = True
            member.result = error_output
            member.wait_for_interaction = None
            member.streaming_media_duration = 0.0
            member.streaming_next_media_duration = 0.0
        if release_request is not None:
            release_request(request_id)
        else:
            states.pop(request_id, None)
        break
    return output
