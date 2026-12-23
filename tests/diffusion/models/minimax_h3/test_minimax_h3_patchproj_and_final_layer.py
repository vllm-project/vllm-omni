# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Parity and distributed route tests for local video_patch_proj and chunked FP32 final_layer."""

from __future__ import annotations

import datetime
import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _FakeColumnLinear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, *, gather_output: bool = True) -> None:
        super().__init__()
        self.input_size = in_features
        self.output_size = out_features
        self.gather_output = gather_output
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.randn(out_features, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x, self.weight, self.bias), None


def _make_final_layer(*, with_audio: bool, fused_pdd: bool) -> h3.MiniMaxH3FinalLayer:
    layer = object.__new__(h3.MiniMaxH3FinalLayer)
    torch.nn.Module.__init__(layer)
    hidden = 16
    layer.pdd_steps = None
    layer.norm = torch.nn.LayerNorm(hidden, elementwise_affine=False)
    layer.adaln_proj = lambda t_emb: (
        torch.zeros((t_emb.shape[0], hidden), dtype=torch.bfloat16),
        torch.zeros((t_emb.shape[0], hidden), dtype=torch.bfloat16),
    )
    layer.video_out = _FakeColumnLinear(hidden, 12)
    layer.audio_out = _FakeColumnLinear(hidden, 8) if with_audio else None
    if fused_pdd:
        heads = {
            "video_out.weight": torch.randn(3, 12, hidden, dtype=torch.float32),
            "video_out.bias": torch.randn(3, 12, dtype=torch.float32),
        }
        if with_audio:
            heads["audio_out.weight"] = torch.randn(3, 8, hidden, dtype=torch.float32)
            heads["audio_out.bias"] = torch.randn(3, 8, dtype=torch.float32)
        layer.fused_pdd_heads = heads
    else:
        layer.fused_pdd_heads = None
    return layer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _two_rank_gloo_worker(rank: int, world_size: int, port: int) -> None:
    import vllm.distributed

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=15),
    )
    try:
        tp_group = dist.new_group(ranks=[0, 1], backend="gloo")
        torch.manual_seed(7)
        hidden = 32
        patch_dim = 12
        shard_h = hidden // world_size
        full_w = torch.randn(hidden, patch_dim, dtype=torch.float32)
        full_b = torch.randn(hidden, dtype=torch.float32)
        x_rows = torch.randn(64, patch_dim, dtype=torch.float32)

        w_shards = list(full_w.chunk(world_size, dim=0))
        b_shards = list(full_b.chunk(world_size, dim=0))

        model = object.__new__(h3.MiniMaxH3DiTModel)
        torch.nn.Module.__init__(model)
        model.hidden_size = hidden
        model.video_patch_proj = _FakeColumnLinear(patch_dim, shard_h, gather_output=True)
        with torch.no_grad():
            model.video_patch_proj.weight.copy_(w_shards[rank])
            model.video_patch_proj.bias.copy_(b_shards[rank])

        orig_get_tp_ws = h3.get_tensor_model_parallel_world_size
        orig_get_tp_group = vllm.distributed.get_tp_group
        orig_all_gather = dist.all_gather
        gather_calls = 0

        def counting_all_gather(tensor_list, tensor, group=None, async_op=False):
            nonlocal gather_calls
            gather_calls += 1
            return orig_all_gather(tensor_list, tensor, group=group, async_op=async_op)

        h3.get_tensor_model_parallel_world_size = lambda: world_size
        vllm.distributed.get_tp_group = lambda: SimpleNamespace(device_group=tp_group)
        dist.all_gather = counting_all_gather
        try:
            expected_init = torch.cat(
                [F.linear(x_rows, wi, bi).to(torch.bfloat16) for wi, bi in zip(w_shards, b_shards)],
                dim=1,
            )
            with torch.no_grad():
                out1 = model._project_video_patch_local(x_rows)
                assert out1 is not None and torch.equal(out1, expected_init)
                assert gather_calls == 2

                out2 = model._project_video_patch_local(x_rows)
                assert out2 is not None and torch.equal(out2, expected_init)
                assert gather_calls == 2

                if rank == 0:
                    model.video_patch_proj.weight.add_(0.25)
                w_shards[0] = w_shards[0] + 0.25
                expected_mut = torch.cat(
                    [F.linear(x_rows, wi, bi).to(torch.bfloat16) for wi, bi in zip(w_shards, b_shards)],
                    dim=1,
                )
                out3 = model._project_video_patch_local(x_rows)
                assert out3 is not None and torch.equal(out3, expected_mut)
                assert gather_calls == 4

                handle = model.video_patch_proj.register_forward_hook(lambda m, args, out: out) if rank == 0 else None
                try:
                    out4 = model._project_video_patch_local(x_rows)
                    assert out4 is None
                    assert gather_calls == 4
                finally:
                    if handle is not None:
                        handle.remove()

                out5 = model._project_video_patch_local(x_rows)
                assert out5 is not None and torch.equal(out5, expected_mut)
                assert gather_calls == 4
        finally:
            h3.get_tensor_model_parallel_world_size = orig_get_tp_ws
            vllm.distributed.get_tp_group = orig_get_tp_group
            dist.all_gather = orig_all_gather
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("t_rows", [4096, 4099])
@pytest.mark.parametrize("with_audio", [False, True])
@pytest.mark.parametrize("fused_pdd", [False, True])
def test_final_layer_chunked_fp32_matches_unchunked(t_rows: int, with_audio: bool, fused_pdd: bool) -> None:
    torch.manual_seed(0)
    layer = _make_final_layer(with_audio=with_audio, fused_pdd=fused_pdd)
    h_bf16 = torch.randn(t_rows, 16, dtype=torch.bfloat16)
    pdd_step = 1 if fused_pdd else None

    with torch.no_grad():
        video_chunked, audio_chunked = layer._forward_chunked_fp32(h_bf16, pdd_step)
        h_fp32 = h_bf16.to(torch.float32)
        if fused_pdd:
            video_ref = layer._fused_pdd_project(h_fp32, "video_out", pdd_step)
            audio_ref = (
                layer._fused_pdd_project(h_fp32, "audio_out", pdd_step) if with_audio else h_fp32.new_empty((t_rows, 0))
            )
        else:
            video_ref, _ = layer.video_out(h_fp32)
            audio_ref = layer.audio_out(h_fp32)[0] if with_audio else h_fp32.new_empty((t_rows, 0))

    assert video_chunked.dtype == torch.float32
    assert audio_chunked.dtype == torch.float32
    assert torch.equal(video_chunked, video_ref)
    assert torch.equal(audio_chunked, audio_ref)


def test_final_layer_chunked_fp32_validates_pdd_step() -> None:
    layer = _make_final_layer(with_audio=False, fused_pdd=True)
    h_bf16 = torch.randn(4096, 16, dtype=torch.bfloat16)
    with torch.no_grad(), pytest.raises(ValueError, match="MiniMax-H3 PDD has 3 fused heads"):
        layer._forward_chunked_fp32(h_bf16, pdd_step=5)


@pytest.mark.parametrize("tp_world", [2, 4])
@pytest.mark.parametrize("n_img", [64, 17000])
def test_local_video_patch_proj_matches_full_fp32_and_caches(
    monkeypatch: pytest.MonkeyPatch,
    tp_world: int,
    n_img: int,
) -> None:
    import vllm.distributed

    torch.manual_seed(1)
    hidden = 32
    patch_dim = 12
    shard_h = hidden // tp_world
    full_w = torch.randn(hidden, patch_dim, dtype=torch.float32)
    full_b = torch.randn(hidden, dtype=torch.float32)
    w_shards = list(full_w.chunk(tp_world, dim=0))
    b_shards = list(full_b.chunk(tp_world, dim=0))

    model = object.__new__(h3.MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.hidden_size = hidden
    model.video_patch_proj = _FakeColumnLinear(patch_dim, shard_h, gather_output=True)
    with torch.no_grad():
        model.video_patch_proj.weight.copy_(w_shards[0])
        model.video_patch_proj.bias.copy_(b_shards[0])

    gather_calls = 0

    def fake_all_reduce(tensor, group=None):
        tensor.mul_(tp_world)

    def fake_all_gather(out_list, tensor, group=None):
        nonlocal gather_calls
        gather_calls += 1
        src = w_shards if tensor.ndim == 2 else b_shards
        for dst, part in zip(out_list, src):
            dst.copy_(part)

    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: tp_world)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(device_group="tp"))
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    x_rows = torch.randn(n_img, patch_dim, dtype=torch.float32)
    expected = torch.cat(
        [F.linear(x_rows, wi, bi).to(torch.bfloat16) for wi, bi in zip(w_shards, b_shards)],
        dim=1,
    )

    with torch.no_grad():
        out1 = model._project_video_patch_local(x_rows)
        assert out1 is not None
        assert out1.dtype == torch.bfloat16
        assert torch.equal(out1, expected)
        assert gather_calls == 2

        out2 = model._project_video_patch_local(x_rows)
        assert out2 is not None
        assert torch.equal(out2, expected)
        assert gather_calls == 2

        w_shards[0] = w_shards[0] + 0.25
        model.video_patch_proj.weight.add_(0.25)
        expected_updated = torch.cat(
            [F.linear(x_rows, wi, bi).to(torch.bfloat16) for wi, bi in zip(w_shards, b_shards)],
            dim=1,
        )
        out3 = model._project_video_patch_local(x_rows)
        assert out3 is not None
        assert torch.equal(out3, expected_updated)
        assert gather_calls == 4


def test_local_video_patch_proj_guards_tp1_grad_compile_and_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.distributed

    model = object.__new__(h3.MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.hidden_size = 32
    model.video_patch_proj = _FakeColumnLinear(12, 16, gather_output=True)
    x_rows = torch.randn(8, 12, dtype=torch.float32)

    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)
    with torch.no_grad():
        assert model._project_video_patch_local(x_rows) is None

    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(device_group="tp"))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group=None: tensor.mul_(2))
    with torch.enable_grad():
        assert model._project_video_patch_local(x_rows) is None

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        assert model._project_video_patch_local(x_rows) is None
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    handle = model.video_patch_proj.register_forward_hook(lambda m, args, out: out)
    try:
        with torch.no_grad():
            assert model._project_video_patch_local(x_rows) is None
    finally:
        handle.remove()


def test_local_video_patch_proj_two_rank_gloo_route_and_invalidation() -> None:
    port = _free_port()
    mp.spawn(_two_rank_gloo_worker, args=(2, port), nprocs=2, join=True)
