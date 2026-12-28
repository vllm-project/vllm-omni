# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the production TP4 wire layouts and schedule on four CPU ranks."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_omni.diffusion.models.vidu_s3.pro_tp4 import exchange_heads, gather_rows, guard_text_reductions, split_experts
from vllm_omni.diffusion.models.vidu_s3.pro_transfer import rank_local, tp4_step

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _fail(*args, **kwargs):
    raise torch.OutOfMemoryError("injected TP4 failure")


def _failure(rank, stage):
    if rank == 2:
        return pytest.raises(torch.OutOfMemoryError, match="injected TP4 failure")
    return pytest.raises(RuntimeError, match=f"{stage} failed on another TP rank")


def _packets(rank, group, cpu_group):
    for counts, groups in [((254, 254, 253, 253), 1), ((4,) * 4, 2)]:
        width = 128
        codes = torch.arange(sum(counts) * width).view(-1, width).remainder(251).to(torch.int8)
        scales = torch.arange(sum(counts) * groups).float().view(-1, groups) / 17
        audio = torch.full((1, 3, 64), rank, dtype=torch.bfloat16)
        shard = codes.split(counts)[rank], scales.split(counts)[rank]

        def gather():
            return gather_rows(lambda: shard, counts, group, cpu_group=cpu_group, audio=audio, source=2)

        if min(counts) != max(counts):
            with pytest.MonkeyPatch.context() as patch:
                if rank == 2:
                    patch.setattr(nn.functional, "pad", _fail)
                with _failure(rank, "INT8 gather preparation"):
                    gather()
        q, s, residual = gather()
        assert torch.equal(q, codes)
        assert torch.equal(s.view(torch.int32), scales.view(torch.int32))
        assert torch.equal(residual, torch.full_like(audio, 2))

    rows = 4
    codes = torch.arange(16 * 512).view(16, 512).remainder(251).to(torch.int8)
    scales = torch.arange(16 * 8).float().view(16, 8) / 19
    local = codes.chunk(4, 1)[rank].contiguous(), scales.chunk(4, 1)[rank]

    def quantize():
        return local

    with _failure(rank, "INT8 head exchange preparation"):
        exchange_heads(_fail if rank == 2 else quantize, rows, group, cpu_group=cpu_group)
    q, s = exchange_heads(quantize, rows, group, cpu_group=cpu_group)
    assert torch.equal(q, codes.chunk(4)[rank])
    assert torch.equal(s, scales.chunk(4)[rank].t())


def _moe(rank, group, cpu_group):
    counts = (7, 6, 6, 6)
    audio = torch.arange(sum(counts) * 8).float().view(-1, 8)
    x = torch.arange(24 * 16).float().view(-1, 16)
    weights = torch.arange(24).float()[:, None]
    indices = torch.arange(24).flip(0)[:, None]

    def compute(tokens, w, indices):
        return tokens + w * 5 + indices * 7 + rank

    reference = compute(x, weights, indices)
    dist.all_reduce(reference, group=group)

    def run(overlap, failure=None):
        calls = 0

        def experts(tokens, w, indices):
            nonlocal calls
            calls += 1
            if rank == 2 and calls == failure:
                raise torch.OutOfMemoryError("expert batch failed")
            return compute(tokens, w, indices)

        def project(full):
            if rank == 2 and failure == "project":
                raise torch.OutOfMemoryError("audio projection failed")
            return full + rank

        side = (audio.split(counts)[rank], counts, project) if overlap else None
        return split_experts(experts, group, x, weights, indices, cpu_group=cpu_group, audio=side)

    def retry(overlap):
        local, partial = run(overlap)
        assert torch.equal(local, reference.chunk(4)[rank])
        if overlap:
            assert torch.equal(partial, audio + rank)
        else:
            assert partial is None

    def fail_padding(*args, **kwargs):
        raise torch.OutOfMemoryError("audio padding failed")

    error = torch.OutOfMemoryError if rank == 2 else RuntimeError
    with pytest.MonkeyPatch.context() as patch:
        if rank == 2:
            patch.setattr(nn.functional, "pad", fail_padding)
        with pytest.raises(
            error, match="audio padding failed" if rank == 2 else "gather preparation failed on another"
        ):
            run(True)
    retry(True)

    for index in (0, 1):
        with pytest.MonkeyPatch.context() as patch:
            if rank == 2:
                output = MagicMock()
                output.__getitem__.side_effect = [x.new_empty((3, 16))] * index + [
                    torch.OutOfMemoryError("injected TP4 failure")
                ]
                patch.setattr(x, "new_empty", lambda shape: output)
            with _failure(rank, "first MoE batch"):
                run(True)
        retry(True)

    for overlap in (False, True):
        stages: list[tuple[int | str, str]] = [(1, "first MoE batch"), (2, "second MoE batch")]
        if overlap:
            stages.append(("project", "MoE audio projection"))
        for failure, stage in stages:
            message = "audio projection failed" if failure == "project" else "expert batch failed"
            with pytest.raises(error, match=message if rank == 2 else f"{stage} failed on another TP rank"):
                run(overlap, failure)
            retry(overlap)


def _uneven_sequence(rank, group, cpu_group):
    from vllm_omni.diffusion.models.vidu_s3.utils import gather_sequence, reduce_scatter_sequence

    counts = (7, 6, 6, 6)
    full = torch.arange(sum(counts) * 8).float().view(-1, 8)
    local = full.split(counts)[rank]
    for op, stage, value, expected in (
        (gather_sequence, "sequence gather preparation", local, full),
        (reduce_scatter_sequence, "sequence reduce-scatter preparation", full, local * 4),
    ):
        with pytest.MonkeyPatch.context() as inject:
            if rank == 2:
                inject.setattr(value, "new_zeros", _fail)
            with _failure(rank, stage):
                op(value, counts, group, cpu_group=cpu_group)
        assert torch.equal(op(value, counts, group, cpu_group=cpu_group), expected)
        with pytest.MonkeyPatch.context() as disabled:
            disabled.setattr(dist, "all_reduce", _fail)
            assert torch.equal(op(value, counts, group), expected)


def _check_boundaries(rank, data_group, cpu_group, forward):
    """Fail just after each synchronous data exchange, before unpack or the next guard."""
    calls = 0
    fail_at = None

    def probe(collective):
        def run(*args, group, async_op=False, **kwargs):
            nonlocal calls
            result = collective(*args, group=group, async_op=async_op, **kwargs)
            if group is data_group and not async_op:
                calls += 1
                if rank == 2 and calls == fail_at:
                    _fail()
            return result

        return run

    def execute():
        nonlocal calls
        calls = 0
        with tp4_step(cpu_group, "forward"):
            return forward()

    with pytest.MonkeyPatch.context() as patch:
        for name in ("all_gather_into_tensor", "all_to_all_single", "reduce_scatter_tensor", "all_reduce", "broadcast"):
            patch.setattr(dist, name, probe(getattr(dist, name)))
        expected = execute()
        assert calls > 0
        for step in range(1, calls + 1):
            fail_at = step
            with _failure(rank, ".*"):
                execute()
            fail_at = None
            torch.testing.assert_close(execute(), expected, rtol=0, atol=0)


@torch.no_grad()
def _backbone(rank, group, cpu_group):
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone as moe
    from vllm_omni.diffusion.models.vidu_s3.utils import split_sequence

    def attention(q, k, v):
        out = nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2)

    def rope(n):
        return moe.RotaryPhases(torch.ones(n, 8), torch.zeros(n, 8), (16,))

    def local(n):
        return split_sequence(torch.randn(n, 64).bfloat16(), group)

    def experts(x, weights, indices):
        return (x.float() * weights[:, :1] + indices[:, :1] + rank).bfloat16()

    torch.manual_seed(42)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(moe, "get_world_group", lambda: SimpleNamespace(cpu_group=cpu_group))
        patch.setattr(moe, "build_vidu_attention", lambda *args, **kwargs: attention)
        patch.setattr(moe, "apply_rotary", lambda x, *args, **kwargs: x)
        block = moe.MoEBlock(
            64,
            4,
            ffn=128,
            condition_ffn=128,
            num_experts=8,
            expert_hidden_size=128,
            top_k=8,
            reference_embeddings=2,
            avatar=True,
            first=False,
            last=False,
            tp_group=group,
            quantized=False,
        )
        block.precompute_adaln((torch.randn(1, 64).bfloat16(),))
        block.x_mlp.router.expert_bias.zero_()
        with pytest.MonkeyPatch.context() as fallback:
            fallback.setattr(block.x_mlp, "split_video", True)
            fallback.setattr(block.x_mlp, "run_experts", lambda tokens, *_: tokens)
            odd = torch.full((777, 64), rank, dtype=torch.bfloat16)
            torch.testing.assert_close(block.x_mlp(odd, (777,) * 4), odd * 4)

        patch.setattr(block.x_mlp, "run_experts", experts)
        pos = moe.AvatarPositions(
            video=rope(24),
            audio=rope(moe.BODY_AUDIO),
            history_video=rope(0),
            history_audio=rope(0),
            references=rope(8),
            reference_sizes=(8,),
            reference_ids=torch.ones(8, dtype=torch.long),
            caption_tokens=9,
        )
        x, a, refs, caption = local(24), local(moe.BODY_AUDIO), local(8), local(9)
        ck: list[moe.AvatarCaptionKV] = []
        rk: list[moe.AvatarReferenceKV] = []
        vx, ax, rx, cx, _ = block.avatar(x, a, refs, caption, 0, pos, (), caption_pending=ck, reference_pending=rk)
        assert (vx.shape, ax.shape, rx.shape, cx.shape) == (x.shape, a.shape, refs.shape, caption.shape)
        prefill = pos
        pos = pos._replace(references=None)

        def body():
            return block.avatar(x, a, None, None, 0, pos, (), caption_kv=ck[0], reference_kv=rk[0])

        regular = body()
        block.self_attention.tp4_exchange = True
        patch.setattr(block.x_mlp, "can_split", lambda x, counts: counts == (6,) * 4)
        _check_boundaries(rank, group, cpu_group, lambda: block.avatar(x, a, refs, caption, 0, prefill, ()))
        _check_boundaries(rank, group, cpu_group, body)
        torch.testing.assert_close(body(), regular, rtol=0, atol=0)
        attn = block.self_attention
        avatar = attn.avatar

        def fail_after_attention(*args, **kwargs):
            result = avatar(*args, **kwargs)
            inject.setattr(block.norm, "forward", _fail)
            return result

        for stage, module, method in (
            ("sequence gather preparation", block.norm, "forward"),
            ("backbone video QKV", attn.x_qkv, "forward"),
            ("sequence gather preparation", torch.Tensor, "new_zeros"),
            ("heads to sequence", attn.a_qkv, "forward"),
            ("heads to sequence", moe, "apply_rotary"),
            ("heads to sequence", attn, "_attention"),
            ("Avatar video gather preparation", attn.x_proj, "forward"),
            ("Avatar audio projection", attn.a_proj, "forward"),
            ("Avatar audio preparation", attn, "avatar"),
            ("MoE router projection", block.x_mlp.router.proj, "forward"),
            ("MoE expert selection", torch.Tensor, "topk"),
        ):
            with pytest.MonkeyPatch.context() as inject:
                if rank == 2:
                    inject.setattr(module, method, fail_after_attention if method == "avatar" else _fail)
                with _failure(rank, stage):
                    body()
            torch.testing.assert_close(body(), regular, rtol=0, atol=0)

        expected = block.x_mlp(x, (6,) * 4)
        with pytest.MonkeyPatch.context() as inject:
            if rank == 2:
                inject.setattr(block.x_mlp.router.proj, "forward", _fail)
            with _failure(rank, "MoE router projection"):
                block.x_mlp(x, (6,) * 4)
        assert torch.equal(block.x_mlp(x, (6,) * 4), expected)

        editing = moe.MoEBlock(
            64,
            4,
            ffn=128,
            condition_ffn=128,
            num_experts=8,
            expert_hidden_size=128,
            top_k=8,
            reference_embeddings=0,
            avatar=False,
            first=False,
            last=False,
            tp_group=group,
            quantized=False,
        )
        editing.precompute_adaln((torch.randn(1, 64).bfloat16(),))
        editing.self_attention.tp4_exchange = True
        editing.x_mlp.router.expert_bias.zero_()
        patch.setattr(editing.x_mlp, "run_experts", experts)
        edit_pos = moe.EditingPositions(rope(24), rope(0), rope(1), 0)
        edit_refs, edit_caption = torch.randn(17, 64).bfloat16().split((8, 9))

        def edit():
            _, _, conditions = editing.prefill_editing(edit_refs, edit_caption, (rope(len(edit_refs)),), rope(1))
            workspace: moe.EditingAttentionWorkspace = {}
            paired = editing.editing(x, x, 0, conditions, edit_pos, (), True, workspace=workspace)
            target = editing.editing(x, None, 0, conditions, edit_pos, (), True, workspace=workspace)
            return paired, target

        _check_boundaries(rank, group, cpu_group, edit)


def _refiner(rank, group, cpu_group):
    from contextlib import nullcontext

    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner as ref

    def project(q, scales, weight, weight_scale, out, *, autotune):
        out.copy_(q[:, : out.size(1)])

    def quantize(x, size):
        return x.to(torch.int8), torch.ones(x.size(0), x.size(1) // size)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ref, "get_world_group", lambda: SimpleNamespace(cpu_group=cpu_group))
        patch.setattr(ref, "current_omni_platform", SimpleNamespace(device=nullcontext))
        patch.setattr(ref, "build_vidu_attention", lambda *args, **kwargs: nn.Identity())
        patch.setattr(ref.gemm, "_quantize_rows", quantize)
        patch.setattr(ref.gemm, "_int8_matmul", project)
        block = ref.RefinerBlock(256, 4, 256, avatar=True, quantized=True, cp_group=group)
        block.shard_avatar(1, rank)
        attn = block.self_attention
        attn.tp4_exchange = True
        attn.x_qkv.autotune_int8 = True
        video = torch.full((1, 128, 256), rank, dtype=torch.bfloat16)
        audio = torch.full((1, 3, 256), rank, dtype=torch.bfloat16)
        with pytest.MonkeyPatch.context() as inject:
            if rank == 2:
                inject.setattr(ref.gemm, "_int8_matmul", _fail)
            with _failure(rank, "refiner video QKV"):
                attn._gather_qkv(video, (128,) * 4, audio)
        qkv, residual = attn._gather_qkv(video, (128,) * 4, audio)
        assert torch.equal(residual, torch.zeros_like(audio))
        for peer, rows in enumerate(qkv.chunk(4)):
            assert torch.all(rows == peer)

        attn.x_proj.autotune_int8 = True
        heads = torch.arange(4).repeat_interleave(128) + 4 * rank
        values = heads.bfloat16().view(512, 1, 1, 1).expand(-1, 1, 1, 64)
        with pytest.MonkeyPatch.context() as inject:
            if rank == 2:
                inject.setattr(ref.gemm, "_int8_matmul", _fail)
            with _failure(rank, "refiner output exchange"):
                attn.project_output(values, attn.x_proj, (128,) * 4)
        output = attn.project_output(values, attn.x_proj, (128,) * 4)
        expected = (4 * torch.arange(4) + rank).repeat_interleave(64).bfloat16()
        assert torch.equal(output, expected.expand(1, 128, 256))

        patch.setattr(ref, "apply_rotary", lambda x, *args, **kwargs: x)
        patch.setattr(ref, "refiner_affine", lambda x, scale: x * scale)
        patch.setattr(attn.a_qkv, "forward", lambda x: x[:, :, :192])
        patch.setattr(attn, "attend", lambda q, k, v: q.permute(2, 1, 0, 3))
        rope = SimpleNamespace(cos=torch.empty(512))

        def attention():
            return attn(video, audio, rope, None, qkv=qkv, audio_scale=torch.tensor(2))

        with pytest.MonkeyPatch.context() as inject:
            if rank == 2:
                inject.setattr(attn.a_qkv, "forward", _fail)
            with _failure(rank, "refiner local attention"):
                attention()
        vx, ax = attention()
        _check_boundaries(rank, group, cpu_group, attention)
        assert torch.equal(vx, video)
        expected = (2 * torch.arange(4)).repeat_interleave(64).bfloat16()
        assert torch.equal(ax, expected.expand(1, 3, 256))

        attn.x_qkv = nn.Linear(256, 192, bias=False, dtype=torch.bfloat16)
        with pytest.MonkeyPatch.context() as inject:
            if rank == 2:
                inject.setattr(audio, "contiguous", _fail)
            with _failure(rank, "refiner audio broadcast preparation"):
                attn._gather_qkv(video, (128,) * 4, audio)
        _, residual = attn._gather_qkv(video, (128,) * 4, audio)
        assert torch.equal(residual, torch.zeros_like(audio))
        _check_boundaries(rank, group, cpu_group, lambda: attn._gather_qkv(video, (128,) * 4, audio))

        editing = ref.RefinerAttention(256, 4, avatar=False, quantized=False, cp_group=group)
        editing.tp4_exchange = True
        patch.setattr(editing, "attend", attn.attend)
        uneven = SimpleNamespace(cos=torch.empty(510))
        shard = video[:, : 128 if rank < 2 else 127]
        _check_boundaries(rank, group, cpu_group, lambda: editing(shard, None, uneven, None))


def _upload_errors(rank, group):
    from contextlib import nullcontext

    from vllm_omni.diffusion.models.vidu_s3 import pro_offload

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.accelerator, "current_stream", lambda device: MagicMock())
        patch.setattr(torch.accelerator, "device_index", lambda index: nullcontext())
        patch.setattr(torch, "Stream", lambda device: MagicMock(device_index=0))

        def copy(module, device):
            if rank == 1:
                raise RuntimeError("copy failed")

        patch.setattr(pro_offload, "upload", copy)
        with pytest.raises(RuntimeError, match="copy failed" if rank == 1 else "another TP rank"):
            with pro_offload.overlap_upload(nn.Identity(), torch.device("cpu"), group):
                dist.barrier(group=group)

        patch.setattr(pro_offload, "upload", lambda module, device: None)
        for method, stage in (
            ("__init__", "starting backbone upload"),
            ("__exit__", "input preparation and backbone upload"),
        ):
            with pytest.MonkeyPatch.context() as pool:
                if rank == 2:
                    original = getattr(pro_offload.ThreadPoolExecutor, method)

                    def fail_pool(*args, call=original, **kwargs):
                        call(*args, **kwargs)
                        _fail()

                    pool.setattr(pro_offload.ThreadPoolExecutor, method, fail_pool)
                with _failure(rank, stage):
                    with pro_offload.overlap_upload(nn.Identity(), torch.device("cpu"), group):
                        dist.barrier(group=group)
            with pro_offload.overlap_upload(nn.Identity(), torch.device("cpu"), group):
                dist.barrier(group=group)

        with pytest.raises(RuntimeError, match="preparation failed" if rank == 2 else "another TP rank"):
            with pro_offload.overlap_upload(nn.Identity(), torch.device("cpu"), group):
                dist.barrier(group=group)
                if rank == 2:
                    raise RuntimeError("preparation failed")


@torch.no_grad()
def _text_encoder(rank, group, cpu_group):
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.diffusion.models.t5_encoder import t5_gemma_encoder as t5

    def reduce(x):
        result = x.clone()
        dist.all_reduce(result, group=group)
        return result

    config = SimpleNamespace(
        vocab_size=256,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        intermediate_size=128,
        num_hidden_layers=1,
        rms_norm_eps=1e-5,
        max_position_embeddings=32,
        hidden_activation="silu",
    )
    with pytest.MonkeyPatch.context() as patch:
        tp = SimpleNamespace(world_size=4, rank_in_group=rank, all_reduce=reduce)
        patch.setattr(parallel_state, "_TP", tp)
        patch.setattr(t5, "get_rope", lambda *args, **kwargs: lambda positions, q, k: (q, k))
        patch.setattr(
            UnquantizedLinearMethod,
            "apply",
            lambda self, layer, x, bias=None: nn.functional.linear(x, layer.weight, bias),
        )
        patch.setattr(torch._dynamo.config, "disable", True)
        torch.manual_seed(16 + rank)
        encoder = t5.T5GemmaEncoderModelTP(config).eval()
        encoder.embed_tokens.use_fused_embedding = False
        for parameter in encoder.parameters():
            nn.init.uniform_(parameter, -0.25, 0.25)
        tokens = torch.tensor([[1, 72, 133, 250]])
        mask = torch.ones_like(tokens)
        expected = encoder(tokens, mask)
        guard_text_reductions(encoder)
        layer = encoder.layers[0]
        for module, operation, stage in (
            (encoder.embed_tokens.quant_method, "embedding", "text embedding"),
            (layer.self_attn.qkv_proj, "forward", "text projection"),
            (layer.self_attn.o_proj.quant_method, "apply", "text projection"),
            (layer.mlp.down_proj.quant_method, "apply", "text projection"),
        ):
            with pytest.MonkeyPatch.context() as inject:
                if rank == 2:
                    inject.setattr(module, operation, _fail)
                with _failure(rank, stage), tp4_step(cpu_group, "text encoding"):
                    encoder(tokens, mask)
            with tp4_step(cpu_group, "text encoding"):
                torch.testing.assert_close(encoder(tokens, mask), expected, rtol=0, atol=0)


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=4, rank=rank, timeout=timedelta(seconds=60))
    try:
        cpu_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=30))
        try:
            _packets(rank, dist.group.WORLD, cpu_group)
            _uneven_sequence(rank, dist.group.WORLD, cpu_group)
            _moe(rank, dist.group.WORLD, cpu_group)
            _backbone(rank, dist.group.WORLD, cpu_group)
            _refiner(rank, dist.group.WORLD, cpu_group)
            _uneven_sequence(rank, dist.group.WORLD, cpu_group)
            _text_encoder(rank, dist.group.WORLD, cpu_group)
        finally:
            dist.destroy_process_group(cpu_group)
        _upload_errors(rank, dist.group.WORLD)
        with pytest.raises(RuntimeError, match="bad owner" if rank == 2 else "another TP rank"):
            with rank_local(dist.group.WORLD, "refiner audio"):
                if rank == 2:
                    raise RuntimeError("bad owner")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_tp4_collectives(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)


@pytest.mark.parametrize(("rows", "split"), [(774, True), (776, False), (777, False)])
def test_avatar_moe_split_requires_profiled_rows(monkeypatch, rows, split):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoE

    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    layer = MoE(64, 8, 128, top_k=8, tp_group=object(), quantized=False)
    layer.split_video = True
    with FakeTensorMode():
        local = torch.empty(rows, 64, device="cuda:0", dtype=torch.bfloat16)
        assert layer.can_split(local, (rows,) * 4) is split


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_refiner_loads_local_heads_and_rotates_audio(tmp_path, monkeypatch, rank):
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner
    from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(dense_refiner, "build_vidu_attention", lambda *args, **kwargs: nn.Identity())
    model = nn.Module()
    with torch.device("meta"):
        model.vidu_blocks = nn.ModuleList(
            dense_refiner.RefinerBlock(256, 4, 256, avatar=True, quantized=True, cp_group=object()) for _ in range(2)
        )
    state = {
        name: torch.arange(t.numel()).reshape(t.shape).remainder(251).to(t.dtype)
        for name, t in model.state_dict().items()
    }
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))
    unused = [key for i, block in enumerate(model.vidu_blocks) for key in block.shard_avatar(i, rank)]
    load_weights(model, path, unused_checkpoint_keys=unused)
    for i, block in enumerate(model.vidu_blocks):
        attention = block.self_attention
        assert (block.a_mlp is not None) == (i == rank)
        assert (attention.a_proj is not None) == (i == rank)
        assert attention.audio_source == (0 if i else None)
        for projection in ("x_qkv", "a_qkv"):
            for key in ("weight", "weight_scale"):
                full = state[f"vidu_blocks.{i}.self_attention.{projection}.{key}"]
                assert torch.equal(getattr(getattr(attention, projection), key), full.chunk(4)[rank])
