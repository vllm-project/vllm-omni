# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Two-process USP + TeaCache test for the Helios transformer.

Helios' TeaCache extractor all-reduces the skip/compute decision across the SP
group, because a rank that skips while another computes would deadlock the
Ulysses collectives inside the very blocks it is trying to skip. Each Ulysses
rank only sees its own shard, so the local relative L1 distance differs by
design and the decision can only be trusted after the all-reduce (MAX).

What this test pins, that a single-rank test cannot see:

  * the decision ends up identical on both ranks (recorded per rank and
    compared) - without the sync the ranks diverge and the run either
    deadlocks or produces mismatched outputs;
  * a cached step (step 2, identical input) still yields the same final tensor
    as the ws=1 uncached baseline.

Requires >= 2 devices; skipped otherwise.
"""

import json
import os
import tempfile

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.hook import apply_teacache_hook
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.distributed.sp_plan import (
    SequenceParallelConfig,
    get_sp_plan_from_model,
)
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel
from vllm_omni.diffusion.models.helios.helios_transformer import HeliosTransformer3DModel
from vllm_omni.platforms import current_omni_platform

_TWO_GPU = hardware_marks(res={"cuda": "L4", "npu": "A3"}, num_cards=2)
pytestmark = [pytest.mark.full_model, pytest.mark.diffusion, *_TWO_GPU]

DTYPE = torch.float32
RANDOM_SEED = 42

# Same tiny architecturally faithful config as test_helios_usp_2rank.py: all
# component lengths are even, so ws=2 needs no padding replicas.
TINY_MODEL_KWARGS = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=4,
    attention_head_dim=32,
    in_channels=4,
    out_channels=4,
    text_dim=64,
    freq_dim=32,
    ffn_dim=128,
    num_layers=2,
    rope_dim=(12, 10, 10),
    rope_theta=10000.0,
    guidance_cross_attn=True,
    zero_history_timestep=True,
    has_multi_term_memory_patch=True,
    is_amplify_history=False,
)

BATCH = 1
CUR_FRAMES, LAT_H, LAT_W = 2, 4, 6
HIST_FRAMES = 1
TEXT_LEN = 5

# Large enough that an identical step must be skipped, small enough that the
# relative distance still matters for the very first step.
REL_L1_THRESH = 1e6
NUM_STEPS = 2

MASTER_PORT = "12362"


def _update_env(envs: dict[str, str]) -> None:
    for key, value in envs.items():
        os.environ[key] = value


def _make_inputs(device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(RANDOM_SEED + 1)
    return {
        "hidden_states": torch.randn(BATCH, 4, CUR_FRAMES, LAT_H, LAT_W, device=device, dtype=DTYPE),
        "timestep": torch.full((BATCH,), 500.0, device=device, dtype=DTYPE),
        "encoder_hidden_states": torch.randn(
            BATCH, TEXT_LEN, TINY_MODEL_KWARGS["text_dim"], device=device, dtype=DTYPE
        ),
        "indices_latents_history_short": torch.tensor([[0]], device=device),
        "latents_history_short": torch.randn(BATCH, 4, HIST_FRAMES, LAT_H, LAT_W, device=device, dtype=DTYPE),
    }


def _run(
    local_rank: int,
    world_size: int,
    ulysses_degree: int,
    output_file: str,
    decisions_file: str,
    model_state_file: str,
    is_baseline: bool,
) -> None:
    device = torch.device(f"{current_omni_platform.device_type}:{local_rank}")
    current_omni_platform.set_device(device)
    torch.set_default_device(device)
    torch.set_default_dtype(DTYPE)

    _update_env(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": MASTER_PORT,
        }
    )
    init_distributed_environment()

    parallel_config = DiffusionParallelConfig(
        pipeline_parallel_size=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        sequence_parallel_size=ulysses_degree,
        ulysses_degree=ulysses_degree,
        ring_degree=1,
        allgather_degree=1,
        cfg_parallel_size=1,
    )
    od_config = OmniDiffusionConfig.from_kwargs(
        model="test_model",
        dtype=DTYPE,
        parallel_config=parallel_config,
        diffusion_attention_backend="TORCH_SDPA",
    )
    initialize_model_parallel(
        data_parallel_size=1,
        cfg_parallel_size=1,
        sequence_parallel_size=ulysses_degree,
        ulysses_degree=ulysses_degree,
        ring_degree=1,
        allgather_degree=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
    )

    with set_forward_context(omni_diffusion_config=od_config), set_current_diffusion_config(od_config):
        torch.manual_seed(RANDOM_SEED)
        model = HeliosTransformer3DModel(**TINY_MODEL_KWARGS).to(device).to(DTYPE)

        if is_baseline and local_rank == 0:
            with open(model_state_file, "wb") as f:
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f)

        if world_size > 1:
            torch.distributed.barrier()

        with open(model_state_file, "rb") as f:
            model_state = torch.load(f)
        model.load_state_dict({k: v.to(device).to(DTYPE) for k, v in model_state.items()})

        if not is_baseline:
            plan = get_sp_plan_from_model(model)
            assert plan is not None, "HeliosTransformer3DModel must define _sp_plan"
            apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=ulysses_degree), plan)
            get_forward_context().sp_plan_hooks_applied = True

        # Counters give the decision sequence without reaching into hook state:
        # one entry per executed block loop, so a skipped step adds nothing.
        executed: list[int] = []
        original_run_blocks = model.run_blocks

        def counting_run_blocks(prep):
            executed.append(1)
            return original_run_blocks(prep)

        model.run_blocks = counting_run_blocks

        if not is_baseline:
            apply_teacache_hook(
                model, TeaCacheConfig(transformer_type="HeliosTransformer3DModel", rel_l1_thresh=REL_L1_THRESH)
            )

        inputs = _make_inputs(device)
        outputs = [model(**inputs).sample for _ in range(NUM_STEPS)]
        final = outputs[-1]

        assert len(executed) == 1, (
            f"rank {local_rank}: {NUM_STEPS} identical steps should run the blocks once, ran {len(executed)}"
        )

        if local_rank == 0:
            with open(output_file, "wb") as f:
                torch.save(final.detach().cpu().float(), f)
            with open(decisions_file, "w") as f:
                json.dump({"executed": len(executed), "steps": len(outputs)}, f)

        if world_size > 1:
            torch.distributed.barrier()

        if local_rank != 0:
            # Every rank must have made the same decision; a mismatch here means
            # the MAX all-reduce was lost (and would deadlock larger runs).
            with open(decisions_file, "rb") as f:
                rank0 = json.load(f)
            assert rank0["executed"] == len(executed), (
                f"rank 0 executed {rank0['executed']} block loops, rank {local_rank} executed {len(executed)}: "
                "TeaCache decision is not synced across the SP group"
            )

        if world_size > 1:
            torch.distributed.barrier()

        destroy_distributed_env()


def test_helios_teacache_usp2_matches_single_rank():
    available = current_omni_platform.get_device_count()
    if available < 2:
        pytest.skip(f"Test requires 2 devices but only {available} available")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as f:
        baseline_output = f.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as f:
        sp_output = f.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as f:
        decisions = f.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as f:
        model_state = f.name

    torch.multiprocessing.spawn(
        _run,
        args=(1, 1, baseline_output, decisions, model_state, True),
        nprocs=1,
        join=True,
    )

    os.remove(decisions)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as f:
        sp_decisions = f.name

    torch.multiprocessing.spawn(
        _run,
        args=(2, 2, sp_output, sp_decisions, model_state, False),
        nprocs=2,
        join=True,
    )

    baseline = torch.load(baseline_output)
    sp = torch.load(sp_output)
    torch.testing.assert_close(sp, baseline, atol=1e-4, rtol=1e-4)

    with open(sp_decisions) as f:
        record = json.load(f)
    assert record == {"executed": 1, "steps": NUM_STEPS}

    for path in (baseline_output, sp_output, sp_decisions, model_state):
        os.remove(path)
