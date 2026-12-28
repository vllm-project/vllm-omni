# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A tiny Kandinsky S2V transformer under Ulysses SP and TP against one GPU.

The tiny DiT has 4 heads of 64, two text blocks, one audio block, and speech
injected in visual blocks 0 and 2. Of the two latent grids, 16x24 packs 1884
tokens, which split evenly over 2 and 4 ranks; 18x22 packs 1929, which needs
tail padding and puts the shard boundaries mid-frame. In fp32 SDPA the sharded
runs differ from one GPU by summation order only (~1e-7); a misplaced shard,
head or padding row moves the output by orders of magnitude more.
"""

from __future__ import annotations

import os
import socket
from unittest.mock import patch

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.models.utils import AutoWeightsLoader

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel]

_ARCH = dict(
    in_text_dim=48,
    in_text_dim2=24,
    in_audio_dim=40,
    out_visual_dim=80,
    time_dim=32,
    frame_buckets=(2, 4, 8),
    model_dim=256,
    ff_dim=512,
    num_text_blocks=2,
    num_audio_blocks=1,
    num_visual_blocks=3,
    audio_inject_layers=(0, 2),
    text_rope_max_pos=64,
)
_FRAMES = 16
_CASES = ((16, 24, 61), (18, 22, 64))
_TOLERANCE = 1e-5


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _inputs(model, height: int, width: int, num_audio: int, device: torch.device) -> dict:
    from vllm_omni.diffusion.models.kandinsky_s2v.pipeline_kandinsky_s2v import (
        audio_rope_pos,
        memory_rope_pos,
        roll_memory,
    )

    generator = torch.Generator().manual_seed(height * 1000 + width)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(device)

    memory = roll_memory(model, randn(_FRAMES, height, width, 16))
    return dict(
        hidden_states=randn(_FRAMES, height, width, 16),
        encoder_hidden_states=randn(7, 48),
        timestep=torch.tensor([937.5], device=device),
        audio_hidden_states=randn(num_audio, 40),
        reference_hidden_states=randn(1, height, width, 16),
        memory_hidden_states=tuple(reversed(memory)),
        pooled_projections=randn(1, 24),
        visual_rope_pos=[
            torch.arange(_FRAMES, device=device),
            torch.arange(height // 2, device=device),
            torch.arange(width // 2, device=device),
        ],
        reference_rope_pos=[
            torch.tensor([model.index_rope_ref_image], device=device),
            torch.arange(height // 2, device=device),
            torch.arange(width // 2, device=device),
        ],
        memory_rope_pos=tuple(reversed(memory_rope_pos(model, memory, device))),
        text_rope_pos=torch.arange(7, device=device),
        audio_rope_pos=audio_rope_pos(num_audio, _FRAMES, device),
        scale_factor=(1.0, 2.0, 2.0),
    )


@torch.inference_mode()
def _check_bf16_conditioning(model, checkpoint, device: torch.device, tp_size: int) -> None:
    """Short conditioning sequences need a full-width GEMM before selecting rank-local heads."""
    rank = get_tensor_model_parallel_rank()
    for tower, tokens in (("text_transformer_blocks", 7), ("audio_transformer_blocks", 61)):
        layer = getattr(model, tower)[0].self_attention.to_key.bfloat16()
        prefix = f"{tower}.0.self_attention.to_key"
        weight = checkpoint[f"{prefix}.weight"].to(device, torch.bfloat16)
        bias = checkpoint[f"{prefix}.bias"].to(device, torch.bfloat16)
        x = torch.randn(tokens, weight.shape[1], generator=torch.Generator().manual_seed(7)).to(device, torch.bfloat16)
        expected = torch.nn.functional.linear(x, weight, bias).chunk(tp_size, dim=-1)[rank]
        with patch.object(torch.nn.functional, "linear", wraps=torch.nn.functional.linear) as linear:
            actual = layer(x)
        linear.assert_called_once()
        assert linear.call_args.args[1].shape == weight.shape
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.inference_mode()
def _check_bf16_cancellation(model, device: torch.device) -> None:
    """The first half contributes 4 + 1/64, which would round to 4 before cancellation."""
    ffn = model.visual_transformer_blocks[0].feed_forward.bfloat16()
    dim, width = _ARCH["model_dim"], _ARCH["ff_dim"]
    up = torch.zeros(width, dim, device=device, dtype=torch.bfloat16)
    up[:, 0] = 1
    down = torch.zeros(dim, width, device=device, dtype=torch.bfloat16)
    down[:, 0], down[:, 1], down[:, -1] = 1, 1 / 256, -1
    AutoWeightsLoader(ffn).load_weights([("in_layer.weight", up), ("out_layer.weight", down)])
    x = torch.full((16, dim), 4, device=device, dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(x, up)), down)
    torch.testing.assert_close(ffn(x), expected, atol=0, rtol=0)


def _worker(rank: int, world_size: int, tp_size: int, port: int, output_dir: str) -> None:
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        DIFFUSION_ATTENTION_BACKEND="TORCH_SDPA",
    )
    device = torch.device(f"{current_omni_platform.device_type}:{rank}")
    current_omni_platform.set_device(device)
    sp_size = world_size // tp_size
    init_distributed_environment(world_size=world_size, rank=rank)
    initialize_model_parallel(
        data_parallel_size=1,
        cfg_parallel_size=1,
        sequence_parallel_size=sp_size,
        ulysses_degree=sp_size,
        ring_degree=1,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=1,
    )
    od_config = OmniDiffusionConfig(
        model=output_dir,
        dtype=torch.float32,
        parallel_config=DiffusionParallelConfig(
            sequence_parallel_size=sp_size, ulysses_degree=sp_size, tensor_parallel_size=tp_size
        ),
    )
    try:
        from vllm_omni.diffusion.models.kandinsky_s2v import KandinskyS2VTransformer3DModel

        with (
            set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device=str(device)))),
            set_forward_context(omni_diffusion_config=od_config),
            set_current_diffusion_config(od_config),
        ):
            model = KandinskyS2VTransformer3DModel(**_ARCH).to(device)
            weights_path = os.path.join(output_dir, "weights.pt")
            if world_size == 1:
                generator = torch.Generator().manual_seed(7)
                checkpoint = {
                    name: torch.randn(param.shape, generator=generator) * 0.05
                    for name, param in model.named_parameters()
                }
                torch.save(checkpoint, weights_path)
            checkpoint = torch.load(weights_path, weights_only=True)
            assert AutoWeightsLoader(model).load_weights(checkpoint.items()) == set(checkpoint)
            model.eval()
            if sp_size > 1:
                apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=sp_size), model._sp_plan)
                get_forward_context().sp_plan_hooks_applied = True

            for height, width, num_audio in _CASES:
                with torch.inference_mode():
                    out = model(**_inputs(model, height, width, num_audio, device))
                assert out.shape == (_FRAMES, height, width, 80)
                path = os.path.join(output_dir, f"{height}x{width}.pt")
                if world_size == 1:
                    torch.save(out.cpu(), path)
                else:
                    expected = torch.load(path, weights_only=True).to(device)
                    torch.testing.assert_close(out, expected, rtol=_TOLERANCE, atol=_TOLERANCE)
            if tp_size > 1:
                _check_bf16_conditioning(model, checkpoint, device, tp_size)
                _check_bf16_cancellation(model, device)
    finally:
        destroy_distributed_env()


def _launch(world_size: int, output_dir: str, tp_size: int = 1) -> None:
    torch.multiprocessing.spawn(_worker, args=(world_size, tp_size, _find_free_port(), output_dir), nprocs=world_size)


@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_two_gpus_match_one_gpu(tmp_path) -> None:
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 2:
        pytest.skip("requires two CUDA GPUs")
    _launch(1, str(tmp_path))
    _launch(2, str(tmp_path))
    _launch(2, str(tmp_path), tp_size=2)


@hardware_test(res={"cuda": "L4"}, num_cards=4)
def test_four_gpus_match_one_gpu(tmp_path) -> None:
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 4:
        pytest.skip("requires four CUDA GPUs")
    _launch(1, str(tmp_path))
    for tp_size in (1, 2, 4):
        _launch(4, str(tmp_path), tp_size=tp_size)
