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


@pytest.mark.parametrize(("k", "n"), [(128, 64), (153, 192), (4096, 256), (16320, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gelu_w4a8_linear_matches_eager_with_nan_smooth_tail(k: int, n: int, dtype: torch.dtype):
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import w4a8_linear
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
    out_3d = w4a8_linear(x_3d, layer.weight, layer.group_scale, layer.channel_scale, layer.inv_smooth, apply_gelu=True)
    assert out_3d.shape == (2, m, n)
    assert torch.isfinite(out_3d[:, 0]).all()
    torch.testing.assert_close(out_3d[:, 0], _oracle(x_3d[:, 0], apply_gelu=True), rtol=tol, atol=tol)

    actual = layer.forward_gelu(x)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, _oracle(x, apply_gelu=True) + layer.bias, rtol=tol, atol=tol)
    torch.testing.assert_close(actual, layer(F.gelu(x)), rtol=tol, atol=tol)

    empty = layer.forward_gelu(x[:0])
    assert empty.shape == (0, n) and empty.dtype == dtype


@torch.inference_mode()
def test_avatar_backbone_cuda_graph_references_cache_and_swap():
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

    eager = _build(29)
    graphed = _build(29)
    graphed.enable_avatar_graph()

    inp_gen = torch.Generator().manual_seed(41)
    head_video = torch.randn((1, channels, 1, 2, 2), generator=inp_gen, dtype=torch.float32)
    prompt_a = torch.randn((1, 5, text_dim), generator=inp_gen, dtype=dtype)
    prompt_b = torch.randn((1, 7, text_dim), generator=inp_gen, dtype=dtype)
    refs_two = (
        torch.randn((1, channels, 1, 2, 2), generator=inp_gen, dtype=torch.float32),
        torch.randn((1, channels, 1, 1, 3), generator=inp_gen, dtype=torch.float32),
    )
    refs_three = (
        torch.randn((1, channels, 1, 2, 2), generator=inp_gen, dtype=torch.float32),
        torch.randn((1, channels, 1, 2, 1), generator=inp_gen, dtype=torch.float32),
        torch.randn((1, channels, 1, 1, 2), generator=inp_gen, dtype=torch.float32),
    )
    total_audio_steps = HEAD_AUDIO + 6 * BODY_AUDIO
    dac_all = torch.randn((1, dac_channels, total_audio_steps), generator=inp_gen, dtype=dtype)
    speech_all = torch.randn((1, speech_channels, total_audio_steps), generator=inp_gen, dtype=dtype)

    prefill_base = dict(
        mode="prefill",
        cond_video_latent=head_video,
        resolution=(32, 32),
        seed=7,
        prompt=prompt_a,
        prompt_mask=None,
        audio_ref=dac_all[:, :, :HEAD_AUDIO],
        speech_cond=speech_all[:, :, :HEAD_AUDIO],
        references=refs_two,
    )
    eager_head = eager.infer(ViduS3AvatarBackboneRequest(**prefill_base, cache_references=False))
    graphed_head = graphed.infer(ViduS3AvatarBackboneRequest(**prefill_base, cache_references=True))
    assert torch.allclose(graphed_head, eager_head, atol=1e-2, rtol=1e-2)
    assert graphed.avatar_reference_inputs is refs_two
    assert len(graphed.avatar_reference_cache) == 1

    schedule = [
        (None, refs_two),
        (None, refs_two),
        (prompt_b, refs_two),
        (None, refs_three),
        (None, refs_three),
        (None, ()),
    ]
    for idx, (prompt, refs) in enumerate(schedule):
        lo = HEAD_AUDIO + idx * BODY_AUDIO
        hi = lo + BODY_AUDIO
        base = dict(
            mode="decode",
            cond_video_latent=None,
            resolution=(32, 32),
            seed=7,
            prompt=prompt,
            prompt_mask=None,
            audio_ref=dac_all[:, :, lo:hi],
            speech_cond=speech_all[:, :, lo:hi],
            references=refs,
        )
        e_out = eager.infer(ViduS3AvatarBackboneRequest(**base, cache_references=False))
        g_out = graphed.infer(ViduS3AvatarBackboneRequest(**base, cache_references=True))
        assert torch.allclose(g_out, e_out, atol=1e-2, rtol=1e-2)

    assert graphed.avatar_reference_inputs is None
    assert graphed.avatar_reference_cache == ()
    assert graphed.avatar_graph.enabled is True
    assert graphed.avatar_cond_graph.enabled is True
    assert graphed.avatar_graph.eager_calls == 0
    assert graphed.avatar_cond_graph.eager_calls == 0
    assert graphed.avatar_cond_graph.replays == 4
    assert graphed.avatar_graph.replays == 18
