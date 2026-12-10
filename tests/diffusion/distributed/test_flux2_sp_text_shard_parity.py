# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FLUX.2-dev under Ulysses or Ring SP on two real ranks, with sharded and with replicated text.

A small random-weight ``Flux2Transformer2DModel`` runs once on one rank and once at
Ulysses=2 or Ring=2 through its ``_sp_plan`` hooks. The text is sharded across the ranks
when its length divides by the SP size and stays replicated otherwise; both outputs must
match the single-rank run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, DiffusionParallelConfig, OmniDiffusionConfig

_TWO_CARD = hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)

_CONFIG = dict(
    in_channels=8,
    num_layers=1,
    num_single_layers=2,
    attention_head_dim=16,
    num_attention_heads=4,
    joint_attention_dim=16,
    timestep_guidance_channels=32,
    axes_dims_rope=(4, 4, 4, 4),
)
_IMAGE_SEQ_LEN = 8


def _degrees(layout: str, world_size: int) -> dict[str, int]:
    return {f"{layout}_degree": world_size} if world_size > 1 else {}


def _od_config(degrees: dict[str, int]) -> OmniDiffusionConfig:
    return OmniDiffusionConfig(
        parallel_config=DiffusionParallelConfig(**degrees),
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )


def _make_inputs(text_len: int, reverse_text_ids: bool, device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(1234)
    img_ids = torch.zeros(_IMAGE_SEQ_LEN, 4)
    img_ids[:, 2] = torch.arange(_IMAGE_SEQ_LEN) // 4
    img_ids[:, 3] = torch.arange(_IMAGE_SEQ_LEN) % 4
    txt_ids = torch.zeros(text_len, 4)
    txt_ids[:, 3] = torch.arange(text_len).flip(0) if reverse_text_ids else torch.arange(text_len)
    inputs = dict(
        hidden_states=torch.randn(1, _IMAGE_SEQ_LEN, _CONFIG["in_channels"]),
        encoder_hidden_states=torch.randn(1, text_len, _CONFIG["joint_attention_dim"]),
        timestep=torch.tensor([0.5]),
        guidance=torch.tensor([4.0]),
        img_ids=img_ids,
        txt_ids=txt_ids,
    )
    return {name: tensor.to(device) for name, tensor in inputs.items()}


def _worker(
    rank: int, world_size: int, layout: str, text_len: int, reverse_text_ids: bool, init_method: str, queue
) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
    from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
    from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel
    from vllm_omni.diffusion.models.flux2.flux2_transformer import Flux2Transformer2DModel
    from vllm_omni.platforms import current_omni_platform

    device = torch.device(f"{current_omni_platform.device_type}:{rank}")
    current_omni_platform.set_device(device)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device=current_omni_platform.device_type))):
        init_distributed_environment(
            world_size=world_size, rank=rank, local_rank=rank, distributed_init_method=init_method
        )
        try:
            degrees = _degrees(layout, world_size)
            initialize_model_parallel(**degrees)
            od_config = _od_config(degrees)
            with set_current_diffusion_config(od_config), set_forward_context(omni_diffusion_config=od_config):
                model = Flux2Transformer2DModel(**_CONFIG, od_config=od_config).to(device).eval()
            torch.manual_seed(7)
            with torch.no_grad():
                for name, param in sorted(model.named_parameters()):
                    if param.ndim > 1:
                        param.normal_(std=0.15)
                    else:
                        param.fill_(0.0 if name.endswith("bias") else 1.0)
            if world_size > 1:
                apply_sequence_parallel(model, SequenceParallelConfig(**degrees), model._sp_plan)
            text_lens: list[int] = []
            hook = model.single_transformer_blocks[0].register_forward_pre_hook(
                lambda module, args, kwargs: text_lens.append(kwargs["text_seq_len"]), with_kwargs=True
            )
            with torch.no_grad(), set_forward_context(omni_diffusion_config=od_config):
                get_forward_context().sp_plan_hooks_applied = world_size > 1
                (output,) = model(**_make_inputs(text_len, reverse_text_ids, device), return_dict=False)
                split_text = get_forward_context().split_text_embed_in_sp
            hook.remove()
            queue.put(
                dict(rank=rank, output=output.float().cpu().clone(), text_len=text_lens[0], split_text=split_text)
            )
        finally:
            destroy_distributed_env()


def _run(world_size: int, layout: str, text_len: int, rendezvous: Path, reverse_text_ids: bool = False) -> list[dict]:
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        queue = manager.Queue()
        torch.multiprocessing.spawn(
            _worker,
            args=(world_size, layout, text_len, reverse_text_ids, rendezvous.as_uri(), queue),
            nprocs=world_size,
        )
        return sorted((queue.get() for _ in range(world_size)), key=lambda report: report["rank"])


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.parallel
@pytest.mark.parametrize(("text_len", "split_text"), [(6, True), (5, False)])
@pytest.mark.parametrize("layout", ["ulysses", "ring"])
@pytest.mark.parametrize("world_size", [pytest.param(2, marks=_TWO_CARD)])
def test_flux2_sp2_matches_one_rank(world_size: int, layout: str, text_len: int, split_text: bool, tmp_path: Path):
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    (baseline,) = _run(1, layout, text_len, tmp_path / "baseline")
    reports = _run(world_size, layout, text_len, tmp_path / "parallel")
    for report in reports:
        rank = report["rank"]
        assert report["split_text"] is split_text, f"[rank {rank}] text sharding decision"
        expected_text_len = text_len // world_size if split_text else text_len
        assert report["text_len"] == expected_text_len, f"[rank {rank}] single-stream blocks saw the wrong text length"
        torch.testing.assert_close(report["output"], baseline["output"], rtol=1e-4, atol=1e-4, msg=f"[rank {rank}]")
    if split_text:
        for report in _run(world_size, layout, text_len, tmp_path / "reversed", reverse_text_ids=True):
            assert not torch.allclose(report["output"], baseline["output"], rtol=1e-4, atol=1e-4), (
                f"[rank {report['rank']}] the output does not depend on the text positions"
            )
