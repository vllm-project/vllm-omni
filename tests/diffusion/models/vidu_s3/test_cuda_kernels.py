# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 kernels on CUDA against their eager expressions."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1),
]


@pytest.fixture(autouse=True)
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")


def _eager_swiglu(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_swiglu_matches_the_eager_expression_bit_for_bit(dtype):
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import swiglu

    generator = torch.Generator().manual_seed(0)
    for tokens in (257, 1, 4096):
        x = (torch.randn((3, tokens, 2 * 96), generator=generator) * 6).to("cuda", dtype)
        assert torch.equal(swiglu(x), _eager_swiglu(x))


def test_swiglu_matches_the_eager_expression_for_every_finite_bf16_gate():
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import swiglu

    gate = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = gate[gate.float().isfinite()].to("cuda")
    generator = torch.Generator().manual_seed(1)
    for _ in range(4):
        up = torch.randn(gate.shape, generator=generator).to("cuda", torch.bfloat16)
        x = torch.cat((gate[:, None], up[:, None]), dim=-1)
        actual, expected = swiglu(x), _eager_swiglu(x)
        assert torch.equal(actual.isnan(), expected.isnan())
        assert torch.equal(actual.nan_to_num(), expected.nan_to_num())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_int8_linear_does_not_depend_on_the_tile(monkeypatch, dtype, group_size):
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    generator = torch.Generator().manual_seed(0)
    m, k, n = 300, 512, 384
    x = torch.randn((m, k), generator=generator).to("cuda", dtype)
    weight = torch.randint(-64, 64, (n, k), generator=generator, dtype=torch.int8).to("cuda")
    scale = (torch.rand((n, k // group_size), generator=generator) * 0.02 + 1e-3).to("cuda")
    outputs = []
    for tile in ((16, 64, 4, 2), (64, 128, 4, 2), (64, 128, 4, 3), (128, 128, 8, 2)):
        monkeypatch.setattr(
            gemm,
            "_int8_tile",
            lambda m, n, group, device, tile=tile: (tile[0], tile[1], max(32, group), tile[2], tile[3]),
        )
        outputs.append(gemm.int8_linear(x, weight, scale))
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])
    assert outputs[0].float().abs().mean().item() > 0.05


def _fill(module: torch.nn.Module, generator: torch.Generator) -> None:
    tensors = [*module.named_parameters(), *module.named_buffers()]
    for name, tensor in tensors:
        if tensor.dtype == torch.int8:
            values = torch.randint(-64, 64, tensor.shape, generator=generator, dtype=torch.int8)
        elif name.endswith("weight_scale"):
            values = torch.rand(tensor.shape, generator=generator) * 0.02 + 1e-3
        else:
            values = torch.randn(tensor.shape, generator=generator) * 0.5
        tensor.data.copy_(values.to(tensor.dtype))


@torch.inference_mode()
@pytest.mark.parametrize("step", [1, 2])
def test_editing_block_gives_the_same_target_with_reused_source_keys_and_values(step):
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import KV, DenseBlock, EditingConditions, EditingPositions
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary, video_rotary

    generator = torch.Generator().manual_seed(0)
    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads, height, width = 256, 4, 6, 8
    block = DenseBlock(hidden, heads, 512, avatar=False, last=False, quantized=True, dtype=dtype)
    block.register_buffer("x_modulation", torch.empty(3, 4, hidden, dtype=dtype), persistent=False)
    _fill(block, generator)
    block.to(device)

    def tokens(count: int, *shape: int) -> torch.Tensor:
        return torch.randn((count, *shape), generator=generator).to(device, dtype)

    head_dim = hidden // heads
    conditions = EditingConditions(
        KV(tokens(5, heads, head_dim), tokens(5, heads, head_dim)),
        KV(tokens(7, heads, head_dim), tokens(7, heads, head_dim)),
    )
    video = video_rotary([(1, height, width)], 0, head_dim, device, mode="pow")
    segment = temporal_rotary(1, 1, head_dim, device, mode="pow", dtype=dtype)
    pos = EditingPositions(video, video, segment, 0)
    target, source = tokens(height * width, hidden), tokens(height * width, hidden)

    arguments: tuple = (conditions, [], pos)
    _, _, _, source_kv = block.forward_editing(target, source, 3 - step, *arguments, cache_sink=True)
    full, _, full_kv, same_source_kv = block.forward_editing(target, source, step, *arguments, cache_sink=True)
    assert torch.equal(source_kv.key, same_source_kv.key) and torch.equal(source_kv.value, same_source_kv.value)
    reused, _, reused_kv, _ = block.forward_editing(
        target, None, step, conditions, [], pos, cache_sink=True, source_kv=source_kv
    )
    assert full.float().abs().mean().item() > 0.05
    assert torch.equal(full, reused)
    assert torch.equal(full_kv.key, reused_kv.key) and torch.equal(full_kv.value, reused_kv.value)


@torch.inference_mode()
def test_avatar_block_gives_the_same_audio_stream_with_reused_caption_keys_and_values():
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import DenseBlock
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary

    generator = torch.Generator().manual_seed(0)
    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads = 256, 4
    block = DenseBlock(hidden, heads, 512, avatar=True, last=False, quantized=True, dtype=dtype)
    block.register_buffer("x_modulation", torch.empty(3, 4, hidden, dtype=dtype), persistent=False)
    block.register_buffer("a_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
    block.register_buffer("c_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
    _fill(block, generator)
    block.to(device)

    caption = torch.randn((9, hidden), generator=generator).to(device, dtype)
    audio = torch.randn((25, hidden), generator=generator).to(device, dtype)
    audio_rope = temporal_rotary(0, 25, hidden // heads, device, mode="pow")
    arguments: tuple = (audio, None, [], audio_rope, None, None, None, (9,))

    _, first_audio, _, first, first_raw = block.prepare_conditions(caption, *arguments)
    kept, reused_audio, _, reused, reused_raw = block.prepare_conditions(caption, *arguments, caption_kv=first.caption)
    assert kept is caption
    assert first_audio.float().abs().mean().item() > 0.05
    assert torch.equal(first_audio, reused_audio)
    for one, other in ((first.audio, reused.audio), (first.caption, reused.caption), (first_raw, reused_raw)):
        assert torch.equal(one.key, other.key) and torch.equal(one.value, other.value)


@torch.inference_mode()
@pytest.mark.parametrize("head_dim", [64, 128])
def test_apply_rotary_out_and_add_bias_match_eager(head_dim):
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, video_rotary

    generator = torch.Generator().manual_seed(5)
    device, dtype = torch.device("cuda", 0), torch.bfloat16
    phases = video_rotary([(2, 3, 4)], 0, head_dim, device, mode="exp2")
    x = torch.randn((24, 4, head_dim), generator=generator).to(device, dtype)
    bias = torch.randn((head_dim,), generator=generator).to(device, dtype)

    expected = apply_rotary(x, phases) + bias
    fused = apply_rotary(x, phases, add_bias=bias)
    assert torch.equal(fused, expected)

    out_buf = torch.empty_like(x)
    written = apply_rotary(x, phases, add_bias=bias, out=out_buf)
    assert written is out_buf
    assert torch.equal(out_buf, expected)

    inplace = x.clone()
    written_inplace = apply_rotary(inplace, phases, add_bias=bias, out=inplace)
    assert written_inplace is inplace
    assert torch.equal(inplace, expected)

    ring = torch.randn((32, 4, head_dim), generator=generator).to(device, dtype)
    expected_overlap = apply_rotary(ring[:24].clone(), phases, add_bias=bias)
    apply_rotary(ring[:24], phases, add_bias=bias, out=ring[4:28])
    assert torch.equal(ring[4:28], expected_overlap)

    raw_bytes = torch.empty(24 * 4 * head_dim * 4, device=device, dtype=torch.uint8)
    aliased_out = raw_bytes.view(torch.float32).view(24, 4, head_dim)
    aliased_in = raw_bytes[: 24 * 4 * head_dim * 2].view(torch.bfloat16).view(24, 4, head_dim)
    aliased_in.copy_(x)
    expected_fp32 = apply_rotary(x, phases, output_dtype=torch.float32, add_bias=bias)
    written_fp32 = apply_rotary(aliased_in, phases, output_dtype=torch.float32, add_bias=bias, out=aliased_out)
    assert written_fp32 is aliased_out
    assert torch.equal(aliased_out, expected_fp32)


@torch.inference_mode()
@pytest.mark.parametrize("quantized", [False, True])
def test_avatar_backbone_cuda_graph_matches_eager_and_preserves_kv_namedtuple(quantized: bool):
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import (
        KV,
        ChunkKV,
        Conditions,
        DenseBlock,
        FinalLayer,
        ViduS3DenseBackbone,
    )
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary, video_rotary

    generator = torch.Generator().manual_seed(9)
    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads, channels = 256, 4, 16
    head_dim = hidden // heads

    backbone = object.__new__(ViduS3DenseBackbone)
    torch.nn.Module.__init__(backbone)
    backbone.device = device
    backbone.dtype = dtype
    backbone.task = "avatar"
    backbone.cp_group = None
    backbone.sink_chunks = 1
    backbone.window_chunks = 2
    backbone.avatar_graph = None
    backbone.avatar_cond_graph = None
    backbone._active_prepared_kv = None
    backbone.patch_embed = torch.nn.Linear(channels, hidden, dtype=dtype)
    backbone.a_embed = torch.nn.Linear(hidden, hidden, dtype=dtype)
    backbone.c_embed = torch.nn.Module()
    backbone.c_embed.y_embedding = torch.empty(32, hidden, dtype=dtype)
    block = DenseBlock(
        hidden, heads, 512, avatar=True, last=False, quantized=quantized, dtype=dtype, reference_embeddings=4
    )
    block.register_buffer("x_modulation", torch.empty(4, 4, hidden, dtype=dtype), persistent=False)
    block.register_buffer("a_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
    block.register_buffer("c_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
    final_layer = FinalLayer(hidden, channels, dtype=dtype)
    final_layer.register_buffer("scale", torch.empty(4, hidden, dtype=dtype), persistent=False)
    backbone.vidu_blocks = torch.nn.ModuleList([block])
    backbone.final_layer = final_layer
    _fill(backbone, generator)
    backbone.to(device).eval()

    audio1 = torch.randn((8, hidden), generator=generator).to(device, dtype)
    audio2 = torch.randn((8, hidden), generator=generator).to(device, dtype)
    cap_kv = (
        KV(
            torch.randn((6, heads, head_dim), generator=generator).to(device, dtype),
            torch.randn((6, heads, head_dim), generator=generator).to(device, dtype),
        ),
    )
    hist_chunk = ChunkKV(
        [
            KV(
                torch.randn((4, heads, head_dim), generator=generator).to(device, dtype),
                torch.randn((4, heads, head_dim), generator=generator).to(device, dtype),
            )
        ],
        [
            KV(
                torch.randn((4, heads, head_dim), generator=generator).to(device, dtype),
                torch.randn((4, heads, head_dim), generator=generator).to(device, dtype),
            )
        ],
    )
    audio_rope = temporal_rotary(4, 8, head_dim // 4, device, mode="exp2")
    audio_hist_rope = temporal_rotary(0, 4, head_dim // 4, device, mode="exp2")
    video_rope = video_rotary([(1, 2, 2)], 1, head_dim, device, mode="exp2")
    hist_rope = video_rotary([(1, 2, 2)], 0, head_dim, device, mode="exp2")

    _, _, _, eager_cond1, eager_raw1 = block.prepare_conditions(
        None,
        backbone.a_embed(audio1),
        None,
        [hist_chunk.audio[0]],
        audio_rope,
        audio_hist_rope,
        None,
        None,
        (6,),
        caption_kv=cap_kv[0],
    )
    _, _, _, eager_cond2, eager_raw2 = block.prepare_conditions(
        None,
        backbone.a_embed(audio2),
        None,
        [hist_chunk.audio[0]],
        audio_rope,
        audio_hist_rope,
        None,
        None,
        (6,),
        caption_kv=cap_kv[0],
    )

    backbone.enable_avatar_graph()
    assert backbone.avatar_graph is not None and backbone.avatar_cond_graph is not None

    hist_len, cap_len = backbone._prepare_avatar_cond_buffers((hist_chunk,), cap_kv)
    ak1, av1, rk1 = backbone.avatar_cond_graph(
        audio=audio1,
        audio_rope=audio_rope,
        audio_history_rope=audio_hist_rope,
        hist_len=hist_len,
        cap_len=cap_len,
        keep_alive=(backbone._avatar_cond_static_bufs,),
    )
    ak2, av2, rk2 = backbone.avatar_cond_graph(
        audio=audio2,
        audio_rope=audio_rope,
        audio_history_rope=audio_hist_rope,
        hist_len=hist_len,
        cap_len=cap_len,
        keep_alive=(backbone._avatar_cond_static_bufs,),
    )
    assert backbone.avatar_cond_graph.enabled is True
    assert backbone.avatar_cond_graph.captures == 1
    assert backbone.avatar_cond_graph.replays == 2
    assert backbone.avatar_cond_graph.eager_calls == 0
    assert torch.allclose(ak1[0], eager_cond1.audio.key, atol=1e-2, rtol=1e-2)
    assert torch.allclose(av1[0], eager_cond1.audio.value, atol=1e-2, rtol=1e-2)
    assert torch.allclose(rk1[0], eager_raw1.key, atol=1e-2, rtol=1e-2)
    assert torch.allclose(ak2[0], eager_cond2.audio.key, atol=1e-2, rtol=1e-2)
    assert torch.allclose(av2[0], eager_cond2.audio.value, atol=1e-2, rtol=1e-2)
    assert torch.allclose(rk2[0], eager_raw2.key, atol=1e-2, rtol=1e-2)

    conds = [Conditions(None, KV(ak1[0], av1[0]), cap_kv[0])]
    video_history = ([hist_chunk.video[0]],)
    prepared, sig = backbone._prepare_reusable_avatar_kv(conds, video_history, hist_rope, 4, min_capacity=64)

    v1 = torch.randn((4, channels), generator=generator).to(device, dtype)
    v2 = torch.randn((4, channels), generator=generator).to(device, dtype)
    eager1, eager_kv1 = backbone(v1, 1, conds, (hist_chunk,), video_rope, hist_rope, write=True)
    eager2, eager_kv2 = backbone(v2, 1, conds, (hist_chunk,), video_rope, hist_rope, write=True)

    backbone._active_prepared_kv = prepared
    try:
        g1, g_kv1 = backbone.avatar_graph(
            video=v1, step=1, video_rope=video_rope, write=True, variant=sig, keep_alive=(prepared,)
        )
        g2, g_kv2 = backbone.avatar_graph(
            video=v2, step=1, video_rope=video_rope, write=True, variant=sig, keep_alive=(prepared,)
        )
    finally:
        backbone._active_prepared_kv = None

    assert backbone.avatar_graph.enabled is True
    assert backbone.avatar_graph.captures == 1
    assert backbone.avatar_graph.replays == 2
    assert backbone.avatar_graph.eager_calls == 0
    assert torch.allclose(g1, eager1, atol=1e-2, rtol=1e-2)
    assert torch.allclose(g2, eager2, atol=1e-2, rtol=1e-2)
    assert isinstance(g_kv1[0], KV) and isinstance(g_kv2[0], KV)
    assert g_kv1[0].key.data_ptr() != g_kv2[0].key.data_ptr()
    assert g_kv1[0].value.data_ptr() != g_kv2[0].value.data_ptr()
    assert torch.allclose(g_kv1[0].key, eager_kv1[0].key, atol=1e-2, rtol=1e-2)
    assert torch.allclose(g_kv1[0].value, eager_kv1[0].value, atol=1e-2, rtol=1e-2)
    assert torch.allclose(g_kv2[0].key, eager_kv2[0].key, atol=1e-2, rtol=1e-2)
    assert torch.allclose(g_kv2[0].value, eager_kv2[0].value, atol=1e-2, rtol=1e-2)


@torch.inference_mode()
def test_avatar_backbone_cuda_graph_rolling_eviction_and_prompt_update():
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import (
        BODY_AUDIO,
        HEAD_AUDIO,
        DenseBlock,
        FinalLayer,
        ViduS3DenseBackbone,
    )
    from vllm_omni.diffusion.models.vidu_s3.layers import CaptionEmbedding, RMSNorm
    from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3AvatarBackboneRequest

    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads, channels, dac_channels, speech_channels, text_dim = 256, 4, 16, 16, 16, 32

    def _build(seed: int) -> ViduS3DenseBackbone:
        gen = torch.Generator().manual_seed(seed)
        backbone = object.__new__(ViduS3DenseBackbone)
        torch.nn.Module.__init__(backbone)
        backbone.device = device
        backbone.dtype = dtype
        backbone.task = "avatar"
        backbone.cp_group = None
        backbone.num_heads = heads
        backbone.dac_channels = dac_channels
        backbone.speech_channels = speech_channels
        backbone.rope_interpolate_factor = 1.0
        backbone.timesteps = (0.0, 0.75, 0.953125, 1.0)
        backbone.sink_chunks = 1
        backbone.window_chunks = 2
        backbone.avatar_graph = None
        backbone.avatar_cond_graph = None
        backbone._active_prepared_kv = None
        backbone.patch_embed = torch.nn.Sequential(
            torch.nn.Linear(channels, hidden, dtype=dtype), RMSNorm(hidden, dtype=dtype)
        )
        backbone.a_embed = torch.nn.Sequential(
            torch.nn.Linear(dac_channels + speech_channels, hidden, dtype=dtype), RMSNorm(hidden, dtype=dtype)
        )
        backbone.c_embed = CaptionEmbedding(text_dim, hidden, 32, dtype=dtype, buffer_dtype=dtype)
        block = DenseBlock(
            hidden, heads, 512, avatar=True, last=False, quantized=False, dtype=dtype, reference_embeddings=4
        )
        block.register_buffer("x_modulation", torch.empty(4, 4, hidden, dtype=dtype), persistent=False)
        block.register_buffer("a_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
        block.register_buffer("c_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
        final_layer = FinalLayer(hidden, channels, dtype=dtype)
        final_layer.register_buffer("scale", torch.empty(4, hidden, dtype=dtype), persistent=False)
        backbone.vidu_blocks = torch.nn.ModuleList([block])
        backbone.final_layer = final_layer
        _fill(backbone, gen)
        backbone.to(device).eval()
        backbone.reset()
        return backbone

    eager = _build(21)
    graphed = _build(21)
    graphed.enable_avatar_graph()
    assert graphed.avatar_graph is not None and graphed.avatar_cond_graph is not None

    inp_gen = torch.Generator().manual_seed(33)
    head_video = torch.randn((1, channels, 1, 2, 2), generator=inp_gen, dtype=torch.float32)
    prompt_a = torch.randn((1, 5, text_dim), generator=inp_gen, dtype=dtype)
    prompt_b = torch.randn((1, 7, text_dim), generator=inp_gen, dtype=dtype)
    total_audio_steps = HEAD_AUDIO + 5 * BODY_AUDIO
    dac_all = torch.randn((1, dac_channels, total_audio_steps), generator=inp_gen, dtype=dtype)
    speech_all = torch.randn((1, speech_channels, total_audio_steps), generator=inp_gen, dtype=dtype)

    prefill_req = ViduS3AvatarBackboneRequest(
        mode="prefill",
        cond_video_latent=head_video,
        resolution=(32, 32),
        seed=7,
        prompt=prompt_a,
        prompt_mask=None,
        audio_ref=dac_all[:, :, :HEAD_AUDIO],
        speech_cond=speech_all[:, :, :HEAD_AUDIO],
    )
    eager_head = eager.infer(prefill_req)
    graphed_head = graphed.infer(prefill_req)
    assert torch.allclose(graphed_head, eager_head, atol=1e-2, rtol=1e-2)

    for idx in range(5):
        lo = HEAD_AUDIO + idx * BODY_AUDIO
        hi = lo + BODY_AUDIO
        req = ViduS3AvatarBackboneRequest(
            mode="decode",
            cond_video_latent=None,
            resolution=(32, 32),
            seed=7,
            prompt=prompt_b if idx == 3 else None,
            prompt_mask=None,
            audio_ref=dac_all[:, :, lo:hi],
            speech_cond=speech_all[:, :, lo:hi],
        )
        e_out = eager.infer(req)
        g_out = graphed.infer(req)
        assert torch.allclose(g_out, e_out, atol=1e-2, rtol=1e-2)

    assert len(graphed.cache) == graphed.sink_chunks + graphed.window_chunks
    assert graphed.avatar_graph.enabled is True
    assert graphed.avatar_cond_graph.enabled is True
    assert graphed.avatar_graph.eager_calls == 0
    assert graphed.avatar_cond_graph.eager_calls == 0
    assert graphed.avatar_graph.replays == 15
    assert graphed.avatar_cond_graph.replays == 4


@torch.inference_mode()
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("task", ["avatar", "editing"])
def test_refiner_cuda_graph_matches_eager_on_capture_and_replay(quantized: bool, task: str):
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import FinalLayer, RefinerBlock, ViduS3DenseRefiner
    from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm

    generator = torch.Generator().manual_seed(3)
    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads, channels, dac_channels = 256, 4, 16, 32
    avatar = task == "avatar"
    refiner = object.__new__(ViduS3DenseRefiner)
    torch.nn.Module.__init__(refiner)
    refiner.device = device
    refiner.dtype = dtype
    refiner.task = task
    refiner.num_heads = heads
    refiner.rope_interpolate_factor = 1.0
    refiner.cp_group = None
    refiner.refiner_graph = None
    refiner.patch_embed = torch.nn.Sequential(
        torch.nn.Linear(channels, hidden, dtype=dtype), RMSNorm(hidden, dtype=dtype)
    )
    refiner.a_embed = (
        torch.nn.Sequential(torch.nn.Linear(dac_channels, hidden, dtype=dtype), RMSNorm(hidden, dtype=dtype))
        if avatar
        else None
    )
    block = RefinerBlock(hidden, heads, 512, avatar=avatar, quantized=quantized)
    block.register_buffer("x_modulation", torch.empty(2, 4, hidden, dtype=torch.float32), persistent=False)
    if avatar:
        block.register_buffer("a_modulation", torch.empty(4, hidden, dtype=torch.float32), persistent=False)
    final_layer = FinalLayer(hidden, channels)
    final_layer.register_buffer("scale", torch.empty(2, hidden, dtype=torch.float32), persistent=False)
    refiner.vidu_blocks = torch.nn.ModuleList([block])
    refiner.final_layer = final_layer
    _fill(refiner, generator)
    refiner.to(device).eval()

    state1 = torch.randn((1, channels, 2, 2, 2), generator=generator, dtype=torch.float32).to(device)
    state2 = torch.randn((1, channels, 2, 2, 2), generator=generator, dtype=torch.float32).to(device)
    audio1 = torch.randn((1, dac_channels, 8), generator=generator).to(device, dtype) if avatar else None
    audio2 = torch.randn((1, dac_channels, 8), generator=generator).to(device, dtype) if avatar else None

    pos1 = refiner.prepare_positions(state1, audio1)
    pos2 = refiner.prepare_positions(state2, audio2)
    eager1 = refiner.forward_with_positions(state1, audio1, pos1)
    eager2 = refiner.forward_with_positions(state2, audio2, pos2)

    refiner.enable_refiner_graph()
    assert refiner.refiner_graph is not None
    graphed1 = refiner.forward_with_positions(state1, audio1, pos1)
    graphed2 = refiner.forward_with_positions(state2, audio2, pos2)

    assert refiner.refiner_graph.enabled is True
    assert refiner.refiner_graph.captures == 1
    assert refiner.refiner_graph.replays == 2
    assert refiner.refiner_graph.eager_calls == 0
    assert torch.allclose(graphed1, eager1, atol=1e-2, rtol=1e-2)
    assert torch.allclose(graphed2, eager2, atol=1e-2, rtol=1e-2)
    assert not torch.equal(graphed1, graphed2)


def _pack_w4a8_matrix(out_dim: int, in_dim: int, generator: torch.Generator, *, poison_tail: bool = False):
    padded = (in_dim + 127) // 128 * 128
    signed = torch.randint(-7, 8, (out_dim, padded), generator=generator, dtype=torch.int32)
    groups = torch.randint(1, 17, (out_dim, padded // 16), generator=generator, dtype=torch.uint8)
    nibbles = (signed.abs() + 8 * (signed < 0)).reshape(out_dim, -1, 128)
    packed = (nibbles[..., :64] + 16 * nibbles[..., 64:]).reshape(out_dim, -1).to(torch.uint8)
    channel = torch.rand(out_dim, generator=generator) * 0.002 + 2e-4
    smooth = torch.rand(padded, generator=generator) + 0.25
    if poison_tail and padded > in_dim:
        smooth[in_dim:] = float("nan")
    return packed, groups, channel, smooth


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("m", "k", "n"), [(19, 128, 128), (77, 153, 192), (300, 512, 384)])
def test_w4a8_linear_does_not_depend_on_the_tile(monkeypatch, dtype, m, k, n):
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    gen = torch.Generator().manual_seed(7)
    x = torch.randn((m, k), generator=gen).to("cuda", dtype)
    packed, gs, cs, smooth = _pack_w4a8_matrix(n, k, gen, poison_tail=True)
    args = tuple(t.to("cuda") for t in (packed, gs, cs, smooth))

    named = {"ROW_BUCKET": gemm.triton.next_power_of_2(m), "PADDED_K": smooth.shape[0]}
    outputs = []
    for tile in gemm._prune_w4a8_tiles(gemm.W4A8_TILES, named):
        # A single candidate bypasses benchmarking and runs that tile.
        monkeypatch.setattr(gemm._packed_matmul_tuned, "configs", [tile])
        try:
            outputs.append(gemm.w4a8_linear(x, *args))
        except gemm.triton.runtime.errors.OutOfResources:
            continue
    assert outputs
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])
    assert torch.isfinite(outputs[0]).all()
    assert outputs[0].float().abs().mean().item() > 1e-3

    empty = gemm.w4a8_linear(x[:0], *args)
    assert empty.shape == (0, n) and empty.dtype == dtype


@pytest.mark.parametrize(("k", "n"), [(128, 64), (153, 192), (4096, 256), (16320, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gelu_w4a8_linear_matches_eager_with_nan_smooth_tail(k: int, n: int, dtype: torch.dtype):
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import gelu_w4a8_linear, w4a8_linear
    from vllm_omni.diffusion.models.vidu_s3.layers import W4A8Linear

    def _unpack_ref(packed: torch.Tensor, gs: torch.Tensor, k_orig: int) -> torch.Tensor:
        out_dim, padded_groups_2 = packed.shape
        blocks = padded_groups_2 // 64
        low = packed.view(out_dim, blocks, 64) & 0xF
        high = (packed.view(out_dim, blocks, 64) >> 4) & 0xF
        nibbles = torch.cat((low, high), dim=-1)
        mag = (nibbles & 7).to(torch.int32)
        signed = torch.where((nibbles & 8) != 0, -mag, mag)
        scales = gs.to(torch.int32).repeat_interleave(16, dim=-1).view(out_dim, blocks, 128)
        return (signed * scales).reshape(out_dim, blocks * 128)[:, :k_orig]

    gen = torch.Generator().manual_seed(41)
    layer = W4A8Linear(k, n, bias=True, dtype=dtype).to("cuda").eval().requires_grad_(False)
    packed, gs, cs, smooth = _pack_w4a8_matrix(n, k, gen, poison_tail=True)
    layer.weight.copy_(packed)
    layer.group_scale.copy_(gs)
    layer.channel_scale.copy_(cs)
    layer.inv_smooth.copy_(smooth)
    layer.bias.copy_(torch.randn(n, generator=gen, dtype=dtype) * 0.1)

    m = 96 if k <= 153 else 8
    x = (torch.randn((m, k), generator=gen) * 1.5).to("cuda", dtype)
    w_int = _unpack_ref(packed.cpu(), gs.cpu(), k).to("cuda")
    sm_valid = smooth[:k].to("cuda")

    def _oracle(t: torch.Tensor, *, apply_gelu: bool) -> torch.Tensor:
        t_in = F.gelu(t) if apply_gelu else t
        scaled = t_in.float() * sm_valid
        row_s = scaled.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * (1.0 / 127.0)
        q = (scaled / row_s).round().clamp(-127, 127).to(torch.int32)
        out_f = (q.to(torch.float64) @ w_int.t().to(torch.float64)).float() * row_s * cs.to("cuda")[None, :]
        return out_f.to(dtype)

    tol = 1e-5 if dtype == torch.float32 else (1e-2 if dtype == torch.bfloat16 else 4e-3)
    w_actual = w4a8_linear(x, layer.weight, layer.group_scale, layer.channel_scale, layer.inv_smooth)
    torch.testing.assert_close(w_actual, _oracle(x, apply_gelu=False), rtol=tol, atol=tol)

    x_3d = torch.randn((2, m, k * 2), generator=gen).to("cuda", dtype)[:, :, ::2]
    x_3d[:, 1] = float("nan")
    out_3d = gelu_w4a8_linear(x_3d, layer.weight, layer.group_scale, layer.channel_scale, layer.inv_smooth)
    assert out_3d.shape == (2, m, n)
    assert torch.isfinite(out_3d[:, 0]).all()
    torch.testing.assert_close(out_3d[:, 0], _oracle(x_3d[:, 0], apply_gelu=True), rtol=tol, atol=tol)

    actual = layer.forward_gelu(x)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, _oracle(x, apply_gelu=True) + layer.bias, rtol=tol, atol=tol)
    torch.testing.assert_close(actual, layer(F.gelu(x)), rtol=tol, atol=tol)

    empty = layer.forward_gelu(x[:0])
    assert empty.shape == (0, n) and empty.dtype == dtype


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(("rows", "dim"), [(0, 128), (17, 12), (17, 96), (17, 153), (17, 512), (64, 4096)])
def test_pro_fused_rms_norm_and_adaln_matches_eager(dtype: torch.dtype, rows: int, dim: int):
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import pro_add_rms_norm_mul, pro_rms_norm, pro_rms_norm_mul

    def eager_norm(t: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
        fp32 = t.float()
        n = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + 1e-6)).to(t.dtype)
        return n if w is None else n * w.to(t.dtype)

    gen = torch.Generator().manual_seed(31)
    x_full = (torch.randn((2, rows, dim * 2), generator=gen) * 1.5).to("cuda", dtype)
    res_full = torch.randn((2, rows, dim * 2), generator=gen).to("cuda", dtype)
    w_full = torch.randn(dim * 2, generator=gen).to("cuda", dtype)
    x = x_full[:, :, ::2]
    res = res_full[:, :, ::2]
    w = w_full[::2]

    rtol = 1e-5 if dtype == torch.float32 else 4e-3
    tol = 1e-5 if dtype == torch.float32 else 4e-3
    torch.testing.assert_close(pro_rms_norm(x, None), eager_norm(x, None), rtol=rtol, atol=tol)
    torch.testing.assert_close(pro_rms_norm(x, w), eager_norm(x, w), rtol=rtol, atol=tol)
    torch.testing.assert_close(pro_rms_norm_mul(x, w), eager_norm(x, None) * w, rtol=rtol, atol=tol)
    torch.testing.assert_close(pro_add_rms_norm_mul(res, x, w), res + eager_norm(x, None) * w, rtol=rtol, atol=tol)
    if rows > 0 and dtype == torch.bfloat16:
        w_f32 = w_full[::2].float()
        torch.testing.assert_close(
            pro_rms_norm_mul(x, w_f32), eager_norm(x, None) * w_f32.to(dtype), rtol=4e-3, atol=4e-3
        )
        from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm as MiniRMSNorm

        edge_x = torch.randn((2, 16), generator=gen).to("cuda", torch.bfloat16) * 3.1
        edge_w = torch.full((16,), 0.375, device="cuda", dtype=torch.bfloat16)
        pro_out = pro_rms_norm(edge_x, edge_w)
        mini_layer = MiniRMSNorm(16).to("cuda", torch.bfloat16)
        mini_layer.weight.data.copy_(edge_w)
        assert not torch.equal(pro_out, mini_layer(edge_x))


@pytest.mark.parametrize("task", ["editing", "avatar"])
@torch.inference_mode()
def test_pro_cuda_graph_avatar_and_editing_parity_reset_and_resize(task: str):
    import math

    from vllm_omni.diffusion.models.vidu_s3.layers import CaptionEmbedding, TimestepEmbedding
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import (
        FinalLayer,
        MoEBlock,
        RMSNorm,
        ViduS3MoEBackbone,
    )
    from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3AvatarBackboneRequest, ViduS3EditingBackboneRequest

    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads, ffn, cond_ffn, experts, exp_ffn, top_k = 256, 4, 256, 256, 8, 128, 2
    channels, text_dim, dac_ch, speech_ch = 16, 32, 8, 8
    avatar = task == "avatar"

    def _fill_w4(mod: torch.nn.Module, gen: torch.Generator) -> None:
        from vllm_omni.diffusion.models.vidu_s3.layers import GroupedW4A8Linear, W4A8Linear

        for sub in mod.modules():
            if isinstance(sub, W4A8Linear):
                w, gs, cs, sm = _pack_w4a8_matrix(sub.weight.shape[0], sub.in_features, gen)
                sub.weight.copy_(w)
                sub.group_scale.copy_(gs)
                sub.channel_scale.copy_(cs)
                sub.inv_smooth.copy_(sm)
            elif isinstance(sub, GroupedW4A8Linear):
                e_cnt, n_out = sub.weight.shape[0], sub.weight.shape[1]
                parts = [_pack_w4a8_matrix(n_out, sub.in_features, gen) for _ in range(e_cnt)]
                sub.weight.copy_(torch.stack([p[0] for p in parts]))
                sub.group_scale.copy_(torch.stack([p[1] for p in parts]))
                sub.channel_scale.copy_(torch.stack([p[2] for p in parts]))
                sub.inv_smooth.copy_(torch.stack([p[3] for p in parts]))

    def _fill_scaled(mod: torch.nn.Module, gen: torch.Generator) -> None:
        _fill(mod, gen)
        for name, param in mod.named_parameters():
            if param.ndim >= 2 and not name.endswith(".weight_scale"):
                param.data.mul_(1.0 / math.sqrt(param.shape[1]))

    def _build(seed: int, timesteps: tuple[float, ...] = (0.0, 0.75, 1.0), depth: int = 3) -> ViduS3MoEBackbone:
        gen = torch.Generator().manual_seed(seed)
        m = object.__new__(ViduS3MoEBackbone)
        torch.nn.Module.__init__(m)
        m.task = task
        m.device = device
        m.dtype = dtype
        m.num_heads = heads
        m.tp_group = None
        m.dac_channels = dac_ch if avatar else 0
        m.speech_channels = speech_ch if avatar else 0
        m.rope_interpolate_factor = 1.0
        m.timesteps = timesteps
        m.timestep_indices = {t: idx for idx, t in enumerate(m.timesteps)}
        m.sink_frames = 4 if avatar else 1
        m.cache_frames = 7 if avatar else 3
        m.patch_embed = torch.nn.Sequential(torch.nn.Linear(channels, hidden, dtype=dtype), RMSNorm(hidden))
        m.a_embed = (
            torch.nn.Sequential(torch.nn.Linear(dac_ch + speech_ch, hidden, dtype=dtype), RMSNorm(hidden))
            if avatar
            else None
        )
        m.c_embed = CaptionEmbedding(text_dim, hidden, 32, dtype=dtype, buffer_dtype=torch.float32)
        m.timestep_embed = TimestepEmbedding(hidden, dtype=dtype)
        m.vidu_blocks = torch.nn.ModuleList(
            MoEBlock(
                hidden,
                heads,
                ffn=ffn,
                condition_ffn=cond_ffn,
                num_experts=experts,
                expert_hidden_size=exp_ffn,
                top_k=top_k,
                reference_embeddings=4 if avatar else 0,
                avatar=avatar,
                first=i == 0,
                last=i == depth - 1,
                tp_group=None,
            )
            for i in range(depth)
        )
        m.final_layer = FinalLayer(hidden, channels)
        _fill_scaled(m, gen)
        _fill_w4(m, gen)
        times = torch.tensor(m.timesteps, dtype=torch.float32, device="cpu")
        embs = tuple(m.timestep_embed(t.reshape(1).to(dtype)) for t in times)
        for blk in m.vidu_blocks:
            blk.precompute_adaln(embs)
        m.final_layer.precompute_adaln(embs)
        m.timestep_embed = None
        m.to(device).eval().requires_grad_(False)
        for blk in m.vidu_blocks:
            if hasattr(blk.x_mlp, "router"):
                blk.x_mlp.router.refresh_fp32_gate()
        m.reset()
        return m

    baseline = _build(55)
    baseline._uses_native_moe_blocks = lambda: False
    static_eager = _build(55)
    graphed = _build(55)
    graphed.enable_cuda_graph()
    assert graphed.pro_graph is not None

    inp = torch.Generator().manual_seed(66)
    prompt = torch.randn((1, 5, text_dim), generator=inp, dtype=dtype)
    prompt2 = torch.randn((1, 5, text_dim), generator=inp, dtype=dtype)
    if avatar:
        from vllm_omni.diffusion.models.vidu_s3.kv_history import BODY_AUDIO, HEAD_AUDIO

        dac = torch.randn((1, dac_ch, HEAD_AUDIO + 5 * BODY_AUDIO), generator=inp, dtype=dtype)
        speech = torch.randn((1, speech_ch, HEAD_AUDIO + 5 * BODY_AUDIO), generator=inp, dtype=dtype)
        head_32 = torch.randn((1, channels, 1, 2, 2), generator=inp, dtype=torch.float32)
        ref_32 = torch.randn((1, channels, 1, 2, 2), generator=inp, dtype=torch.float32)
        reqs = [
            ViduS3AvatarBackboneRequest(
                mode="prefill" if i == 0 else "decode",
                cond_video_latent=head_32 if i == 0 else None,
                resolution=(32, 32),
                seed=21,
                prompt=prompt if i == 0 else (prompt2 if i == 3 else None),
                prompt_mask=None,
                audio_ref=dac[:, :, :HEAD_AUDIO]
                if i == 0
                else dac[:, :, HEAD_AUDIO + (i - 1) * BODY_AUDIO : HEAD_AUDIO + i * BODY_AUDIO],
                speech_cond=speech[:, :, :HEAD_AUDIO]
                if i == 0
                else speech[:, :, HEAD_AUDIO + (i - 1) * BODY_AUDIO : HEAD_AUDIO + i * BODY_AUDIO],
                references=(ref_32,),
                cache_references=True,
            )
            for i in range(6)
        ]
    else:
        ref_32 = torch.randn((1, channels, 1, 2, 2), generator=inp, dtype=torch.float32)
        src_32 = torch.randn((1, channels, 5, 2, 2), generator=inp, dtype=torch.float32)
        reqs = [
            ViduS3EditingBackboneRequest(
                mode="prefill" if i == 0 else "decode",
                source_latent=src_32[:, :, i : i + 1],
                seed=21,
                reference_latents=(ref_32,) if i == 0 else (),
                prompt=prompt if i == 0 else None,
                prompt_mask=None,
            )
            for i in range(5)
        ]

    for idx, r in enumerate(reqs):
        cap_before = graphed.pro_graph.captures
        rep_before = graphed.pro_graph.replays
        b_out = baseline.infer(r)
        s_out = static_eager.infer(r)
        g_out = graphed.infer(r)
        torch.testing.assert_close(g_out, s_out, atol=1e-4, rtol=1e-4)
        rel_base = (s_out.float() - b_out.float()).norm().item() / max(b_out.float().norm().item(), 1e-8)
        assert rel_base < 1.5e-2
        if (avatar and idx <= 1) or (not avatar and idx == 0):
            assert graphed.pro_graph.captures == 0 and graphed.pro_graph.replays == 0
        if idx == 4 and not avatar:
            assert graphed.pro_graph.captures == cap_before
            assert graphed.pro_graph.replays == rep_before + 2
        if avatar and idx == 5:
            assert graphed.pro_graph.captures == cap_before
            assert graphed.pro_graph.replays == rep_before + 2

    assert graphed.pro_graph.enabled is True
    assert graphed.pro_graph.eager_calls == 0
    assert graphed.pro_graph.captures > 0 and graphed.pro_graph.replays > 0
    caps_1 = graphed.pro_graph.captures
    replays_1 = graphed.pro_graph.replays

    graphed.reset()
    static_eager.reset()
    baseline.reset()
    assert static_eager._pro_static_kv_bufs is None and static_eager._pro_edit_static_kv_bufs is None
    for r in reqs:
        s_out = static_eager.infer(r)
        g_out = graphed.infer(r)
        b_out = baseline.infer(r)
        torch.testing.assert_close(g_out, s_out, atol=1e-4, rtol=1e-4)
        assert (s_out.float() - b_out.float()).norm().item() / max(b_out.float().norm().item(), 1e-8) < 1.5e-2
    assert graphed.pro_graph.captures == caps_1
    assert graphed.pro_graph.replays > replays_1

    gen_before = graphed._kv_buf_gen
    clear_sizes: list[int] = []
    orig_clear = graphed.pro_graph.clear

    def counting_clear() -> None:
        clear_sizes.append(graphed.pro_graph.num_graphs)
        orig_clear()

    graphed.pro_graph.clear = counting_clear
    if avatar:
        head_48 = torch.randn((1, channels, 1, 3, 3), generator=inp, dtype=torch.float32)
        reqs_48 = [
            ViduS3AvatarBackboneRequest(
                mode="prefill" if i == 0 else "decode",
                cond_video_latent=head_48 if i == 0 else None,
                resolution=(48, 48),
                seed=23,
                prompt=prompt if i == 0 else None,
                prompt_mask=None,
                audio_ref=dac[:, :, :HEAD_AUDIO]
                if i == 0
                else dac[:, :, HEAD_AUDIO + (i - 1) * BODY_AUDIO : HEAD_AUDIO + i * BODY_AUDIO],
                speech_cond=speech[:, :, :HEAD_AUDIO]
                if i == 0
                else speech[:, :, HEAD_AUDIO + (i - 1) * BODY_AUDIO : HEAD_AUDIO + i * BODY_AUDIO],
                references=(),
            )
            for i in range(5)
        ]
    else:
        ref_48 = torch.randn((1, channels, 1, 3, 3), generator=inp, dtype=torch.float32)
        src_48 = torch.randn((1, channels, 5, 3, 3), generator=inp, dtype=torch.float32)
        reqs_48 = [
            ViduS3EditingBackboneRequest(
                mode="prefill" if i == 0 else "decode",
                source_latent=src_48[:, :, i : i + 1],
                seed=23,
                reference_latents=(ref_48,) if i == 0 else (),
                prompt=prompt if i == 0 else None,
                prompt_mask=None,
            )
            for i in range(5)
        ]
    graphed.reset()
    static_eager.reset()
    baseline.reset()
    cap_before_last_48 = 0
    for idx, r in enumerate(reqs_48):
        if idx == len(reqs_48) - 1:
            cap_before_last_48 = graphed.pro_graph.captures
        s_out = static_eager.infer(r)
        g_out = graphed.infer(r)
        b_out = baseline.infer(r)
        torch.testing.assert_close(g_out, s_out, atol=1e-4, rtol=1e-4)
        assert (s_out.float() - b_out.float()).norm().item() / max(b_out.float().norm().item(), 1e-8) < 1.5e-2
    assert len(clear_sizes) == 1 and clear_sizes[0] > 0
    assert graphed._kv_buf_gen > gen_before
    assert graphed.pro_graph.captures == cap_before_last_48
    assert graphed.pro_graph.eager_calls == 0

    gen_at_48 = graphed._kv_buf_gen
    graphed.reset()
    static_eager.reset()
    for r in reqs[:3]:
        torch.testing.assert_close(graphed.infer(r), static_eager.infer(r), atol=1e-4, rtol=1e-4)
    assert graphed._kv_buf_gen == gen_at_48
    graphed.to("cpu")
    assert graphed.pro_graph.num_graphs == 0
    assert graphed._pro_static_kv_bufs is None and graphed._pro_edit_static_kv_bufs is None

    if not avatar:
        s1 = _build(77, (0.0, 1.0))
        g1 = _build(77, (0.0, 1.0))
        g1.enable_cuda_graph()
        for r in reqs[:3]:
            torch.testing.assert_close(g1.infer(r), s1.infer(r), atol=1e-4, rtol=1e-4)
        assert g1.pro_graph.captures == 2 and g1.pro_graph.replays == 2

        b1 = _build(79, (0.0, 1.0), depth=1)
        b1._uses_native_moe_blocks = lambda: False
        s1_d1 = _build(79, (0.0, 1.0), depth=1)
        out_b1 = b1.infer(reqs[0])
        out_s1 = s1_d1.infer(reqs[0])
        assert (out_s1.float() - out_b1.float()).norm().item() / max(out_b1.float().norm().item(), 1e-8) < 1.5e-2


@pytest.mark.parametrize("kind", ["pro_editing", "pro_avatar"])
@torch.inference_mode()
def test_pro_ar_kv_paged_history_parity_and_graph_replay(kind: str):
    from tests.diffusion.ar_diffusion.test_segmented_kv import make_cache, make_state
    from vllm_omni.diffusion.models.vidu_s3.kv_history import BODY_AUDIO, HEAD_AUDIO
    from vllm_omni.diffusion.models.vidu_s3.layers import (
        CaptionEmbedding,
        GroupedW4A8Linear,
        TimestepEmbedding,
        W4A8Linear,
    )
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import (
        FinalLayer as MoEFinalLayer,
    )
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import (
        MoEBlock,
        ViduS3MoEBackbone,
    )
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import RMSNorm as MoERMSNorm
    from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3AvatarBackboneRequest, ViduS3EditingBackboneRequest
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionSegmentedKVSpec

    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads, channels, text_dim = 256, 4, 16, 32
    head_dim = hidden // heads
    avatar = kind == "pro_avatar"

    def _make_pro(seed: int) -> ViduS3MoEBackbone:
        gen = torch.Generator().manual_seed(seed)
        m = object.__new__(ViduS3MoEBackbone)
        torch.nn.Module.__init__(m)
        m.task, m.device, m.dtype, m.num_heads = "avatar" if avatar else "editing", device, dtype, heads
        m.tp_group = None
        m.dac_channels, m.speech_channels, m.rope_interpolate_factor = (8 if avatar else 0), (8 if avatar else 0), 1.0
        m.timesteps = (0.0, 0.75, 1.0)
        m.timestep_indices = {t: i for i, t in enumerate(m.timesteps)}
        m.sink_frames, m.cache_frames = (4, 7) if avatar else (1, 3)
        m.patch_embed = torch.nn.Sequential(torch.nn.Linear(channels, hidden, dtype=dtype), MoERMSNorm(hidden))
        m.a_embed = (
            torch.nn.Sequential(torch.nn.Linear(16, hidden, dtype=dtype), MoERMSNorm(hidden)) if avatar else None
        )
        m.c_embed = CaptionEmbedding(text_dim, hidden, 32, dtype=dtype, buffer_dtype=torch.float32)
        m.timestep_embed = TimestepEmbedding(hidden, dtype=dtype)
        m.vidu_blocks = torch.nn.ModuleList(
            MoEBlock(
                hidden,
                heads,
                ffn=256,
                condition_ffn=256,
                num_experts=8,
                expert_hidden_size=128,
                top_k=2,
                reference_embeddings=4 if avatar else 0,
                avatar=avatar,
                first=i == 0,
                last=i == 1,
                tp_group=None,
            )
            for i in range(2)
        )
        m.final_layer = MoEFinalLayer(hidden, channels)
        _fill(m, gen)
        for sub in m.modules():
            if isinstance(sub, W4A8Linear):
                w, gs, cs, sm = _pack_w4a8_matrix(sub.weight.shape[0], sub.in_features, gen)
                sub.weight.copy_(w)
                sub.group_scale.copy_(gs)
                sub.channel_scale.copy_(cs)
                sub.inv_smooth.copy_(sm)
            elif isinstance(sub, GroupedW4A8Linear):
                parts = [_pack_w4a8_matrix(sub.weight.shape[1], sub.in_features, gen) for _ in range(8)]
                sub.weight.copy_(torch.stack([p[0] for p in parts]))
                sub.group_scale.copy_(torch.stack([p[1] for p in parts]))
                sub.channel_scale.copy_(torch.stack([p[2] for p in parts]))
                sub.inv_smooth.copy_(torch.stack([p[3] for p in parts]))
        times = torch.tensor(m.timesteps, dtype=torch.float32)
        embs = tuple(m.timestep_embed(t.reshape(1).to(dtype)) for t in times)
        for blk in m.vidu_blocks:
            blk.precompute_adaln(embs)
        m.final_layer.precompute_adaln(embs)
        m.timestep_embed = None
        m.to(device).eval().requires_grad_(False)
        for blk in m.vidu_blocks:
            if hasattr(blk.x_mlp, "router"):
                blk.x_mlp.router.refresh_fp32_gate()
        m.reset()
        return m

    unpaged, paged_m = _make_pro(103), _make_pro(103)
    paged_m.enable_cuda_graph()
    graph = paged_m.pro_graph
    seg_spec = (
        ARDiffusionSegmentedKVSpec(16, 128, 4, 48, 1, 176)
        if avatar
        else ARDiffusionSegmentedKVSpec(16, 32, 3, 16, 1, 48)
    )

    pool = make_cache(
        num_layers=2,
        num_kv_heads=heads,
        head_size=head_dim,
        dtype=dtype,
        available_bytes=64 << 20,
        device=device,
        segmented=seg_spec,
    )
    owner = make_state(pool)
    ar_kv = owner.segmented("main")

    inp = torch.Generator().manual_seed(77)
    prompt = torch.randn((1, 5, text_dim), generator=inp, dtype=dtype)
    if kind == "pro_avatar":
        dac = torch.randn((1, 8, HEAD_AUDIO + 5 * BODY_AUDIO), generator=inp, dtype=dtype)
        speech = torch.randn((1, 8, HEAD_AUDIO + 5 * BODY_AUDIO), generator=inp, dtype=dtype)
        head = torch.randn((1, channels, 1, 2, 2), generator=inp, dtype=torch.float32)
        ref = torch.randn((1, channels, 1, 2, 2), generator=inp, dtype=torch.float32)
        reqs = [
            ViduS3AvatarBackboneRequest(
                mode="prefill" if i == 0 else "decode",
                cond_video_latent=head if i == 0 else None,
                resolution=(32, 32),
                seed=5,
                prompt=prompt if i == 0 else None,
                prompt_mask=None,
                audio_ref=dac[:, :, :HEAD_AUDIO]
                if i == 0
                else dac[:, :, HEAD_AUDIO + (i - 1) * BODY_AUDIO : HEAD_AUDIO + i * BODY_AUDIO],
                speech_cond=speech[:, :, :HEAD_AUDIO]
                if i == 0
                else speech[:, :, HEAD_AUDIO + (i - 1) * BODY_AUDIO : HEAD_AUDIO + i * BODY_AUDIO],
                references=(ref,),
            )
            for i in range(6)
        ]
    else:
        ref = torch.randn((1, channels, 1, 2, 2), generator=inp, dtype=torch.float32)
        src = torch.randn((1, channels, 5, 2, 2), generator=inp, dtype=torch.float32)
        reqs = [
            ViduS3EditingBackboneRequest(
                mode="prefill" if i == 0 else "decode",
                source_latent=src[:, :, i : i + 1],
                seed=5,
                reference_latents=(ref,) if i == 0 else (),
                prompt=prompt if i == 0 else None,
                prompt_mask=None,
            )
            for i in range(5)
        ]

    for idx, req in enumerate(reqs):
        cap_before = graph.captures
        rep_before = graph.replays
        ref_out = unpaged.infer(req)
        got_out = paged_m.infer(req, ar_kv=ar_kv)
        torch.testing.assert_close(got_out, ref_out, atol=1e-4, rtol=1e-4)
        if idx == len(reqs) - 1:
            assert graph.captures == cap_before
            assert graph.replays == rep_before + 2
    assert graph.eager_calls == 0


@torch.inference_mode()
def test_moe_uneven_sequence_sharding(monkeypatch):
    import math

    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary, video_rotary
    from vllm_omni.diffusion.models.vidu_s3.layers import GroupedW4A8Linear, W4A8Linear
    from vllm_omni.diffusion.models.vidu_s3.utils import sequence_counts

    hidden, heads = 256, 4
    device, dtype = torch.device("cuda", 0), torch.bfloat16
    counts = (3, 2, 2, 2)

    class _FakePG4:
        pass

    pg4 = _FakePG4()
    monkeypatch.setattr("torch.distributed.get_world_size", lambda g=None: 4 if g is pg4 else 1)
    monkeypatch.setattr("torch.distributed.get_rank", lambda g=None: 0)
    monkeypatch.setattr(
        "torch.distributed.all_reduce",
        lambda tensor, group=None: tensor.mul_(4) if group is pg4 else None,
    )
    assert sequence_counts(9, pg4) == counts

    gen = torch.Generator().manual_seed(17)

    def _fake_split(t, g):
        return t[: counts[0]] if g is pg4 else t

    def _fake_gather(t, c, g):
        if g is not pg4:
            return t
        if c == counts:
            return torch.cat([t, t[:2].repeat(3, 1)], dim=0)
        x_part, s_part = t[: counts[0]], t[counts[0] :]
        return torch.cat([x_part, s_part, torch.cat([x_part[:2], s_part[:2]], dim=0).repeat(3, 1)], dim=0)

    def _fake_to_seq(t, c, g):
        return t[: counts[0]].repeat(1, 4, 1) if g is pg4 else t

    vrope = video_rotary([(1, 3, 3)], 0, hidden // heads, device, mode="pow")
    sseg = temporal_rotary(1, 1, hidden // heads, device, mode="pow", dtype=dtype)
    buf = (torch.empty((25, 1, 64), device=device, dtype=dtype), torch.empty((25, 1, 64), device=device, dtype=dtype))

    monkeypatch.setattr(moe_backbone, "split_sequence", _fake_split)
    monkeypatch.setattr(moe_backbone, "gather_sequence", _fake_gather)
    monkeypatch.setattr(moe_backbone, "heads_to_sequence", _fake_to_seq)
    monkeypatch.setattr(moe_backbone, "reduce_scatter_sequence", lambda t, c, g: t[: c[0]].mul(4) if g is pg4 else t)
    for is_first in (True, False):
        mblk = moe_backbone.MoEBlock(
            hidden,
            heads,
            ffn=256,
            condition_ffn=256,
            num_experts=8,
            expert_hidden_size=128,
            top_k=2,
            reference_embeddings=0,
            avatar=False,
            first=is_first,
            last=False,
            tp_group=pg4,
        )
        mblk.register_buffer("x_modulation", torch.empty(3, 4, hidden, dtype=dtype), persistent=False)
        mblk.register_buffer("c_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
        _fill(mblk, gen)
        for name, param in mblk.named_parameters():
            if param.is_floating_point() and param.ndim >= 2 and not name.endswith(".weight_scale"):
                param.data.mul_(1.0 / math.sqrt(param.shape[1]))
        for sub in mblk.modules():
            if isinstance(sub, W4A8Linear):
                w, gs, cs, sm = _pack_w4a8_matrix(sub.weight.shape[0], sub.in_features, gen)
                sub.weight.copy_(w)
                sub.group_scale.copy_(gs)
                sub.channel_scale.copy_(cs)
                sub.inv_smooth.copy_(sm)
            elif isinstance(sub, GroupedW4A8Linear):
                parts = [_pack_w4a8_matrix(sub.weight.shape[1], sub.in_features, gen) for _ in range(8)]
                sub.weight.copy_(torch.stack([p[0] for p in parts]))
                sub.group_scale.copy_(torch.stack([p[1] for p in parts]))
                sub.channel_scale.copy_(torch.stack([p[2] for p in parts]))
                sub.inv_smooth.copy_(torch.stack([p[3] for p in parts]))
        mblk.to(device).eval()
        if hasattr(mblk.x_mlp, "router"):
            mblk.x_mlp.router.refresh_fp32_gate()
        x3 = torch.randn((counts[0], hidden), generator=gen).to(device, dtype)
        src3 = torch.randn((counts[0], hidden), generator=gen).to(device, dtype)
        mpos = moe_backbone.EditingPositions(vrope, vrope, sseg, 1)
        mcond = moe_backbone.EditingConditions(
            torch.randn((4, 1, 64), generator=gen).to(device, dtype),
            torch.randn((4, 1, 64), generator=gen).to(device, dtype),
            torch.randn((3, 1, 64), generator=gen).to(device, dtype),
            torch.randn((3, 1, 64), generator=gen).to(device, dtype),
        )
        ref_vo, ref_so, ref_cur = mblk.editing(x3, src3, 2, mcond, mpos, (), False)
        mpkv = mblk.self_attention.prepare_static_editing_kv(mcond, (), mpos, 9, buffers=buf)
        vo, so, cur = mblk.editing_static(x3, src3, 2, mpkv, mpos, video_counts=counts, cache_sink=False, write=True)
        assert vo.shape == (counts[0], hidden) and so.shape == (counts[0], hidden) and cur[0].shape == (9, 1, 64)
        assert (vo.float() - ref_vo.float()).norm().item() / max(ref_vo.float().norm().item(), 1e-8) < 2e-2
        assert (so.float() - ref_so.float()).norm().item() / max(ref_so.float().norm().item(), 1e-8) < 2e-2
        torch.testing.assert_close(cur[0], ref_cur[0], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(cur[1], ref_cur[1], atol=1e-3, rtol=1e-3)
        if not is_first:
            x9 = _fake_gather(x3, counts, pg4)
            rep_out = mblk.x_mlp(x9, counts=None)
            shard_out = mblk.x_mlp(x3, counts=counts)
            assert rep_out.shape == (9, hidden)
            assert shard_out.shape == (counts[0], hidden)
            torch.testing.assert_close(shard_out, rep_out[: counts[0]], atol=1e-3, rtol=1e-3)
