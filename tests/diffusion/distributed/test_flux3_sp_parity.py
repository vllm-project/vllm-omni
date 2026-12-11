# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Flux3 under sequence parallelism on two real ranks, with sharded and with replicated text.

A small random-weight ``Flux3Transformer2DModel`` runs once on one rank and once at
Ulysses 2 or Ring 2, for a text-to-image request, for a batch of two such requests (as
in a batched CFG step), for a request with a conditioning image and for a request with a
conditioning image that does not split, both directly and with precomputed static
conditioning as the pipeline uses it. The image streams are sharded across the ranks
when every stream splits, and the request keeps the full sequence on every rank
otherwise; the text is sharded when its length divides by the SP size and is passed to
attention as replicated joint tokens otherwise. Every output must match the single-rank
run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, DiffusionParallelConfig, OmniDiffusionConfig

_TWO_CARD = hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)

_IMAGE_C = 128
_IMAGE_TOKENS = 8
_CONDITION_TOKENS = 8
_NUM_HEADS = 4
_AXES_DIM = (8, 8, 8, 8)
_CONFIG = dict(
    hidden_size=_NUM_HEADS * sum(_AXES_DIM),
    num_heads=_NUM_HEADS,
    depth=1,
    depth_single_blocks=2,
    depth_late_blocks=0,
    context_in_dim=32,
    vec_in_dim=16,
    mlp_ratio=2.0,
    axes_dim=_AXES_DIM,
    theta=100,
)

_BASELINES: dict[int, dict[str, torch.Tensor]] = {}
_REQUESTS = {
    "t2i": (0, 1),
    "t2i-batch2": (0, 2),
    "i2i": (_CONDITION_TOKENS, 1),
    "i2i-unsplit": (_CONDITION_TOKENS - 1, 1),
}


def _degrees(layout: str, world_size: int) -> dict[str, int]:
    return {f"{layout}_degree": world_size} if world_size > 1 else {}


def _make_inputs(
    text_len: int, device: torch.device, condition_tokens: int, batch: int
) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]]:
    torch.manual_seed(1234)
    ctx = torch.randn(batch, text_len, _CONFIG["context_in_dim"], device=device)
    ctx_ids = torch.zeros(batch, text_len, 4, device=device, dtype=torch.long)
    ctx_ids[..., 3] = torch.arange(text_len, device=device)
    vector = torch.randn(batch, _CONFIG["vec_in_dim"], device=device)
    timesteps_ctx = torch.zeros(batch, text_len, device=device)
    image_ids = torch.zeros(batch, _IMAGE_TOKENS, 4, device=device, dtype=torch.long)
    image_ids[..., 1] = torch.arange(_IMAGE_TOKENS, device=device) // 4
    image_ids[..., 2] = torch.arange(_IMAGE_TOKENS, device=device) % 4
    streams = dict(
        x_image=torch.randn(batch, _IMAGE_TOKENS, _IMAGE_C, device=device),
        x_image_ids=image_ids,
        x_image_timesteps=torch.full((batch, _IMAGE_TOKENS), 0.5, device=device),
    )
    if condition_tokens:
        condition_ids = torch.zeros(batch, condition_tokens, 4, device=device, dtype=torch.long)
        condition_ids[..., 0] = 1
        condition_ids[..., 1] = torch.arange(condition_tokens, device=device) // 4
        condition_ids[..., 2] = torch.arange(condition_tokens, device=device) % 4
        streams.update(
            x_image_cond=torch.randn(batch, condition_tokens, _IMAGE_C, device=device),
            x_image_cond_ids=condition_ids,
            x_image_cond_timesteps=torch.zeros((batch, condition_tokens), device=device),
        )
    return (ctx, ctx_ids, vector, timesteps_ctx), streams


def _worker(rank: int, world_size: int, layout: str, text_len: int, init_method: str, queue) -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.models.flux3.flux3_transformer import Flux3Transformer2DModel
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
            od_config = OmniDiffusionConfig(
                parallel_config=DiffusionParallelConfig(**degrees),
                diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
            )
            with set_current_diffusion_config(od_config), set_forward_context(omni_diffusion_config=od_config):
                model = Flux3Transformer2DModel(**_CONFIG, od_config=od_config).to(device).eval()
            torch.manual_seed(7)
            with torch.no_grad():
                for name, param in sorted(model.named_parameters()):
                    if param.ndim > 1:
                        param.normal_(std=0.15)
                    else:
                        param.fill_(0.0 if name.endswith("bias") else 1.0)
            joint_lens: list[int] = []
            hook = model.single_blocks[0].register_forward_pre_hook(
                lambda module, args, kwargs: joint_lens.append(kwargs["hidden_states"].shape[1]), with_kwargs=True
            )
            outputs = {}
            with torch.no_grad(), set_forward_context(omni_diffusion_config=od_config):
                for request, (condition_tokens, batch) in _REQUESTS.items():
                    args, streams = _make_inputs(text_len, device, condition_tokens=condition_tokens, batch=batch)
                    mods = [mod for mod in ("x_image", "x_image_cond") if mod in streams]
                    static_content = (
                        {"x_image_cond": (streams["x_image_cond"], streams["x_image_cond_timesteps"])}
                        if "x_image_cond" in streams
                        else None
                    )
                    outputs[f"{request}/direct"] = model(*args, **streams)["x_image"]
                    precomputed = model.precompute_static_conditioning(
                        *args, ids_by_mod={mod: streams[f"{mod}_ids"] for mod in mods}, static_content=static_content
                    )
                    outputs[f"{request}/precomputed"] = model(*args, precomputed=precomputed, **streams)["x_image"]
            hook.remove()
            queue.put(
                dict(
                    rank=rank,
                    outputs={path: output.float().cpu().clone() for path, output in outputs.items()},
                    joint_lens=joint_lens,
                )
            )
        finally:
            destroy_distributed_env()


def _run(world_size: int, layout: str, text_len: int, rendezvous: Path) -> list[dict]:
    ctx = torch.multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        queue = manager.Queue()
        torch.multiprocessing.spawn(
            _worker, args=(world_size, layout, text_len, rendezvous.as_uri(), queue), nprocs=world_size
        )
        return sorted((queue.get() for _ in range(world_size)), key=lambda report: report["rank"])


def _baseline(text_len: int, rendezvous: Path) -> dict[str, torch.Tensor]:
    if text_len not in _BASELINES:
        (report,) = _run(1, "ulysses", text_len, rendezvous)
        outputs = report["outputs"]
        for request in _REQUESTS:
            torch.testing.assert_close(
                outputs[f"{request}/precomputed"], outputs[f"{request}/direct"], rtol=1e-4, atol=1e-4
            )
        _BASELINES[text_len] = {request: outputs[f"{request}/direct"] for request in _REQUESTS}
    return _BASELINES[text_len]


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.parallel
@pytest.mark.parametrize(("text_len", "text_sharded"), [(4, True), (5, False)])
@pytest.mark.parametrize("layout", ["ulysses", "ring"])
@pytest.mark.parametrize("world_size", [pytest.param(2, marks=_TWO_CARD)])
def test_flux3_sp2_matches_one_rank(world_size: int, layout: str, text_len: int, text_sharded: bool, tmp_path: Path):
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    baseline = _baseline(text_len, tmp_path / "baseline")
    reports = _run(world_size, layout, text_len, tmp_path / "parallel")
    local_text = text_len // world_size if text_sharded else text_len
    expected_joint_lens = [
        (_IMAGE_TOKENS + condition_tokens) // world_size + local_text
        if condition_tokens % world_size == 0
        else _IMAGE_TOKENS + condition_tokens + text_len
        for condition_tokens, _ in _REQUESTS.values()
        for _ in ("direct", "precomputed")
    ]
    for report in reports:
        rank = report["rank"]
        assert report["joint_lens"] == expected_joint_lens, f"[rank {rank}] sharding"
        for path, output in report["outputs"].items():
            expected = baseline[path.split("/")[0]]
            torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-4, msg=f"[rank {rank}, {path}]")
