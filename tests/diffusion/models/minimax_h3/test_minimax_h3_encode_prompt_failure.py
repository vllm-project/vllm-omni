# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression test for the MiniMax-H3 encoder failure path.

``encode_prompt`` runs the text encoder on the first ``text_encoder_tp_size``
DiT ranks and broadcasts the result to every rank. When the encoder forward
raises on rank 0 (an Ascend operator tiling error, an OOM, a shape mismatch),
rank 0 used to leave the function before the broadcast while the other ranks
entered it, so the failure never reached them. A peer that was still alive in
a later collective left them waiting for the collective timeout; a peer
whose process had already died left the broadcast released with an empty
payload, so the request could even report success with a silently empty
encoder output. Either way the worker was left unusable while ``/health``
kept answering.

The failure is now published to every rank, so all ranks raise the same
error together.

The publication reaches the peers only while every encoder rank can still get
to it: a rank that leaves the encoder group strands the peers of the
collective it was in, and they never reach the publication point. Both cases
below inject the failure into the encoder forward, after the encoder ranks
have completed their last internal collective, and the encoder group is
stubbed out, so no internal collective can strand a peer. A failure that
strands a peer inside an encoder collective is not publishable and is not
covered here.

With ``text_encoder_tp_size > 1`` more than one rank runs the encoder, so
the failure can come from any of them. ``_broadcast_rank0_result`` only
carries rank 0's failure and ignores the payload of every other rank, so a
non-zero encoder rank's failure was dropped and the surviving ranks entered
the output broadcast, which every DiT rank has to join, without it. That is
the same divergence as the rank-0 case, not a smaller one.
``_publish_any_rank_exception`` all-gathers the per-rank failure status
instead, and the second case below covers a failure injected on rank 1.
"""

import os
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.helpers.mark import hardware_test

# Import the pipeline module at module level, like the sibling rank-failure
# regression in tests/diffusion/distributed/test_vae_error_recovery.py. The
# workers import it again under spawn, and importing it here warms the page
# cache, so the two workers reach the rendezvous close together.
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_ENCODER_FAILURE = "npu_rms_norm: NPU function error: call aclnnRmsNorm failed, error code is 561002"

# The workers import the pipeline module (vllm, transformers) before they
# rendezvous, so the rendezvous timeout has to absorb the import skew between
# the two workers, and the watchdog has to cover the import itself plus the
# rendezvous. Both bounds are backstops: the assertion on the elapsed time
# inside the worker is what detects a wedged rank.
_RENDEZVOUS_TIMEOUT = timedelta(seconds=180)
_WATCHDOG_SECONDS = 600


def _encode_prompt_worker(rank, rendezvous, backend, encoder_tp_size, failing_rank, delayed):
    """Drive ``encode_prompt`` on two ranks, with and without a failing encoder."""
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        from vllm_omni.platforms import current_omni_platform

        current_omni_platform.set_device(device)
    dist.init_process_group(
        backend,
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=_RENDEZVOUS_TIMEOUT,
    )
    try:
        # Both group views point at the two-rank gloo world: the tensor
        # collectives use the device group and the object collectives use the
        # CPU group.
        world = SimpleNamespace(device_group=dist.group.WORLD, cpu_group=dist.group.WORLD)
        module.get_world_group = lambda: world

        model = object.__new__(module.MiniMaxH3Pipeline)
        torch.nn.Module.__init__(model)
        model.device = device
        # With one encoder rank the encoder runs on rank 0 only and the other
        # rank waits for the broadcast. That is the configuration that wedged.
        # With two encoder ranks both ranks run it, so either one can fail.
        model.text_encoder_tp_size = encoder_tp_size
        model.processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
        model.tokenizer = lambda text, **kwargs: {"input_ids": [1, 2, 3]}
        model._distribute_encode_inputs = lambda ids, kwargs: ids

        prepared = SimpleNamespace(
            prompt="test",
            media=SimpleNamespace(task="t2va"),
            condition_labels=(),
            images=None,
            qwen_videos=None,
            video_timestamps=None,
        )

        encoded = False

        def fail_if_selected():
            assert encoded
            if rank == failing_rank:
                raise RuntimeError(_ENCODER_FAILURE)

        def unexpected_broadcast(*args, **kwargs):
            pytest.fail("output broadcast reached before publishing the delayed error")

        if delayed:
            model.device = SimpleNamespace(type="npu")
            stream = SimpleNamespace(synchronize=fail_if_selected)
            module.current_omni_platform = SimpleNamespace(current_stream=lambda: stream)
            module._broadcast_tensor = unexpected_broadcast

        def encode_text(ids, kwargs):
            nonlocal encoded
            encoded = True
            if not delayed:
                fail_if_selected()
            return torch.ones(3, 5120, device=device, dtype=torch.bfloat16)

        model._encode_text_hidden = encode_text

        started = time.monotonic()
        try:
            model.encode_prompt(prepared)
            outcome = "returned"
            detail = ""
        except Exception as exc:  # noqa: BLE001
            outcome = "raised"
            detail = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started

        print(f"RANK {rank} OUTCOME {outcome} ELAPSED {elapsed:.3f} DETAIL {detail}", flush=True)
        assert outcome == "raised", f"rank {rank} expected the encoder failure to propagate"
        # The other rank rebuilds the error with a "[rank N]" prefix; both must
        # carry the operator failure so the runner records one error per rank.
        assert _ENCODER_FAILURE in detail, f"rank {rank} lost the operator error: {detail}"
        # The rank that owns the failure names itself, so the other ranks can
        # tell which encoder rank failed. The failing rank keeps its own
        # exception, so it carries no such prefix.
        if rank == failing_rank:
            assert f"[rank {failing_rank}]" not in detail, f"rank {rank} rebuilt its own error: {detail}"
        else:
            assert f"[rank {failing_rank}]" in detail, f"rank {rank} did not learn the failing rank: {detail}"
        # A wedged rank would sit in the collective until the timeout.
        assert elapsed < 30, f"rank {rank} took {elapsed:.1f}s, which suggests it waited on a collective"
    finally:
        dist.destroy_process_group()


def _run_encode_prompt(tmp_path, backend, encoder_tp_size=1, failing_rank=0, delayed=False):
    context = mp.spawn(
        _encode_prompt_worker,
        args=(str(tmp_path / "rendezvous"), backend, encoder_tp_size, failing_rank, delayed),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + _WATCHDOG_SECONDS
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail(f"MiniMax H3 encode_prompt did not finish within {_WATCHDOG_SECONDS} seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


@pytest.mark.cpu
@pytest.mark.parametrize("tp_size,failing_rank", [(1, 0), (2, 1)])
def test_delayed_encoder_failure_precedes_output_broadcast(tmp_path, tp_size, failing_rank):
    _run_encode_prompt(tmp_path, "gloo", encoder_tp_size=tp_size, failing_rank=failing_rank, delayed=True)


@pytest.mark.cpu
def test_two_rank_encoder_failure_reaches_every_rank(tmp_path):
    """A rank-0 encoder failure must not leave the peers waiting in a collective."""
    _run_encode_prompt(tmp_path, "gloo")


@pytest.mark.cpu
def test_two_rank_encoder_failure_on_rank_one_reaches_every_rank(tmp_path):
    """With two encoder ranks, a rank-1 failure must not be dropped.

    ``_broadcast_rank0_result`` only carries rank 0's failure, so before
    the fix rank 1's failure was dropped and the surviving ranks entered the
    output broadcast without it: they either waited there until the
    collective timed out or, when the failed rank's process had already
    died, continued with an empty payload.
    """
    _run_encode_prompt(tmp_path, "gloo", encoder_tp_size=2, failing_rank=1)


@hardware_test(res={"cuda": "L4"}, num_cards=2)
@pytest.mark.parallel
@pytest.mark.skipif(
    os.environ.get("VLLM_TEST_MINIMAX_H3_COLLECTIVES") != "1",
    reason="set VLLM_TEST_MINIMAX_H3_COLLECTIVES=1 with two reserved GPUs",
)
def test_two_rank_encoder_failure_reaches_every_rank_nccl(tmp_path):
    if torch.accelerator.device_count() < 2:
        pytest.skip("requires two GPUs")
    _run_encode_prompt(tmp_path, "nccl")
