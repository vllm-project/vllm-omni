# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Helios USP uneven-split test.

Pins the exact split that ``ulysses_mode='advanced_uaa'`` enables:

  * history components are concatenated and split unevenly, so no token is
    duplicated and no attention key is counted twice;
  * the current chunk keeps its even split (it is re-assembled with an even
    gather), so rank-local lengths differ only in the history part;
  * end to end, a ws=2 UAA run over history tokens that are *not* divisible by
    2 must reproduce the single-rank output for the same weights and inputs.

The history sequence is built with 3 tokens (patch (1,2,2) over a 1x2x6 latent)
so the uneven split gives rank 0 two history tokens and rank 1 one, while the
current chunk (12 tokens) splits 6/6.

Runs ``HeliosTransformer3DModel.forward`` with tiny random weights via
``torch.multiprocessing.spawn``; needs >= 2 devices and is skipped otherwise.
"""

import os
import tempfile

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig, get_sp_plan_from_model
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel
from vllm_omni.diffusion.models.helios.helios_transformer import HeliosTransformer3DModel
from vllm_omni.platforms import current_omni_platform

_L4_TWO_GPU = hardware_marks(res={"cuda": "L4"}, num_cards=2)
pytestmark = [pytest.mark.full_model, pytest.mark.diffusion, *_L4_TWO_GPU]

RANDOM_SEED = 42
DTYPE = torch.float32  # SDPA fallback keeps the tolerance tight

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
CUR_FRAMES, LAT_H, LAT_W = 2, 4, 6  # -> 12 current tokens (6 per rank)
HIST_FRAMES, HIST_H, HIST_W = 1, 2, 6  # -> 3 history tokens (2 + 1 unevenly)
TEXT_LEN = 5


def _update_env(envs_dict: dict[str, str]) -> None:
    for k, v in envs_dict.items():
        os.environ[k] = v


def _make_inputs(device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(RANDOM_SEED + 1)
    return {
        "hidden_states": torch.randn(BATCH, 4, CUR_FRAMES, LAT_H, LAT_W, device=device, dtype=DTYPE),
        "timestep": torch.full((BATCH,), 500.0, device=device),
        "encoder_hidden_states": torch.randn(
            BATCH, TEXT_LEN, TINY_MODEL_KWARGS["text_dim"], device=device, dtype=DTYPE
        ),
        "indices_latents_history_short": torch.tensor([[0]], device=device),
        "latents_history_short": torch.randn(BATCH, 4, HIST_FRAMES, HIST_H, HIST_W, device=device, dtype=DTYPE),
    }


def helios_forward_on_model(
    local_rank: int,
    world_size: int,
    ulysses_mode: str,
    output_file: str,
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
            "MASTER_PORT": "12371",
        }
    )
    init_distributed_environment()

    sp_size = world_size
    parallel_config = DiffusionParallelConfig(
        pipeline_parallel_size=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        sequence_parallel_size=sp_size,
        ulysses_degree=sp_size,
        ring_degree=1,
        allgather_degree=1,
        cfg_parallel_size=1,
        ulysses_mode=ulysses_mode,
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
        sequence_parallel_size=sp_size,
        ulysses_degree=sp_size,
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

        if sp_size > 1:
            # Mirror registry._apply_sequence_parallel_if_enabled: install the
            # proj_out gather hook and flip sp_plan_hooks_applied so sp_active
            # follows the manual _sp_shard_depth bump in Helios forward().
            plan = get_sp_plan_from_model(model)
            assert plan is not None, "HeliosTransformer3DModel must define _sp_plan"
            apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=sp_size), plan)
            get_forward_context().sp_plan_hooks_applied = True

        inputs = _make_inputs(device)
        output = model(**inputs).sample

        assert output.shape == (BATCH, 4, CUR_FRAMES, LAT_H, LAT_W), f"unexpected output shape {output.shape}"

        if local_rank == 0:
            with open(output_file, "wb") as f:
                torch.save(output.detach().cpu().float(), f)

        destroy_distributed_env()


def test_uaa_uneven_split_matches_single_rank():
    """ws=2 UAA with an indivisible history sequence must equal the ws=1 run."""
    available_devices = current_omni_platform.get_device_count()
    if available_devices < 2:
        pytest.skip(f"Test requires 2 devices but only {available_devices} available")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as f:
        baseline_output_file = f.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as f:
        uneven_output_file = f.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as f:
        model_state_file = f.name

    try:
        torch.multiprocessing.spawn(
            helios_forward_on_model,
            args=(1, "strict", baseline_output_file, model_state_file, True),
            nprocs=1,
        )
        torch.multiprocessing.spawn(
            helios_forward_on_model,
            args=(2, "advanced_uaa", uneven_output_file, model_state_file, False),
            nprocs=2,
        )

        with open(baseline_output_file, "rb") as f:
            baseline = torch.load(f)
        with open(uneven_output_file, "rb") as f:
            uneven = torch.load(f)

        assert baseline.shape == uneven.shape
        max_abs_diff = (baseline - uneven).abs().max().item()
        assert torch.allclose(baseline, uneven, atol=1e-3, rtol=1e-3), (
            f"uneven-split output diverges from single-rank baseline: max_abs_diff={max_abs_diff:.6e}"
        )
    finally:
        for path in [baseline_output_file, uneven_output_file, model_state_file]:
            if os.path.exists(path):
                os.remove(path)
