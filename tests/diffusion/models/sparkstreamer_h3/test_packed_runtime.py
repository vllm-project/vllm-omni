# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear

from vllm_omni.diffusion.models.sparkstreamer_h3 import (
    attention,
    checkpoint,
    config,
    quantization,
    rola,
    runtime,
    transformer,
    vae,
)
from vllm_omni.diffusion.models.sparkstreamer_h3.ops import block_sparse

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("diffusers", [False, True])
@pytest.mark.parametrize("tp", [1, 2])
def test_mixed_packed_loader(diffusers, tp, monkeypatch):
    from vllm.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=tp, rank_in_group=tp - 1))
    model = object.__new__(transformer.SparkARTransformer)
    nn.Module.__init__(model)
    model._diffusers_weights = diffusers
    model._serialized_weight_map = {}
    model._rope_theta = 10000.0
    model.arch = SimpleNamespace(num_attention_heads=2, attention_head_dim=2, rope_inv_freq_len=2)
    model.rope = nn.Module()
    model.rope.register_buffer("inv_freq", torch.zeros(2))
    block = nn.Module()
    model.blocks = nn.ModuleList([block])
    block.attn = nn.Module()
    block.mlp = nn.Module()
    cfg = quantization.QATMixedConfig(layer_formats={"mlp.fc1": "nvfp4", "mlp.fc2": "nvfp4"})

    block.attn.qkv_proj = QKVParallelLinear(32, 2, 2, bias=False, quant_config=cfg, prefix="blocks.0.attn.qkv_proj")
    block.attn.out_proj = RowParallelLinear(64, 4, bias=False, quant_config=cfg, prefix="blocks.0.attn.out_proj")
    block.mlp.fc1 = MergedColumnParallelLinear(32, [4, 4], bias=False, quant_config=cfg, prefix="blocks.0.mlp.fc1")
    block.mlp.fc2 = RowParallelLinear(64, 4, bias=False, quant_config=cfg, prefix="blocks.0.mlp.fc2")

    weights = {}
    for leaf, width in (("weight_codes", 32), ("weight_scales", 1)):
        if diffusers:
            for i, key in enumerate("qkv"):
                weights[f"transformer_blocks.0.attn.to_{key}.{leaf}"] = torch.full((4, width), i, dtype=torch.uint8)
        else:
            rows = torch.arange(3, dtype=torch.uint8).repeat_interleave(2).repeat(2)
            weights[f"blocks.0.attn.qkv_proj.{leaf}"] = rows[:, None].expand(-1, width)
    out_proj = "transformer_blocks.0.attn.to_out.0" if diffusers else "blocks.0.attn.out_proj"
    for leaf, width in (("weight_codes", 64), ("weight_scales", 2)):
        cols = torch.arange(2, dtype=torch.uint8).repeat_interleave(width // 2)
        weights[f"{out_proj}.{leaf}"] = cols[None, :].expand(4, -1).contiguous()
    fc = "transformer_blocks.0.ff.net.0.proj" if diffusers else "blocks.0.mlp.fc1"
    for leaf, width in (("weight_codes", 16), ("weight_scales", 2)):
        rows = torch.arange(2, dtype=torch.uint8).repeat_interleave(4)
        weights[f"{fc}.{leaf}"] = rows[:, None].expand(-1, width)
    weights[f"{fc}.weight_global_scale"] = torch.tensor(2.0)
    fc2 = "transformer_blocks.0.ff.net.2" if diffusers else "blocks.0.mlp.fc2"
    for leaf, width in (("weight_codes", 32), ("weight_scales", 4)):
        cols = torch.arange(2, dtype=torch.uint8).repeat_interleave(width // 2)
        weights[f"{fc2}.{leaf}"] = cols[None, :].expand(4, -1).contiguous()
    weights[f"{fc2}.weight_global_scale"] = torch.tensor(3.0)
    loaded = model.load_weights(weights.items())
    assert set(dict(model.named_parameters())) <= loaded
    n = 4 // tp
    for leaf in ("weight_codes", "weight_scales"):
        assert getattr(block.attn.qkv_proj, leaf)[:, 0].tolist() == [0] * n + [1] * n + [2] * n
        assert getattr(block.mlp.fc1, leaf)[:, 0].tolist() == ([1] * n + [0] * n if diffusers else [0] * n + [1] * n)
        out_slice = getattr(block.attn.out_proj, leaf)[0].tolist()
        fc2_slice = getattr(block.mlp.fc2, leaf)[0].tolist()
        if tp == 2:
            assert set(out_slice) == {1}
            assert set(fc2_slice) == {1}
        else:
            assert out_slice[0] == 0 and out_slice[-1] == 1
            assert fc2_slice[0] == 0 and fc2_slice[-1] == 1
    assert block.mlp.fc1.weight_global_scale.item() == 2.0
    assert block.mlp.fc2.weight_global_scale.item() == 3.0
    del weights[f"{fc}.weight_global_scale"]
    with pytest.raises(ValueError, match="missing packed"):
        model.load_weights(weights.items())


@pytest.mark.parametrize("tp", [1, 2])
def test_nvfp4_writer_uses_logical_width_and_reduces_partial(monkeypatch, tp):
    import vllm.distributed

    model = nn.Module()
    block = nn.Module()
    model.blocks = nn.ModuleList([block])
    block.mlp = nn.Module()
    layer = object.__new__(RowParallelLinear)
    nn.Module.__init__(layer)
    block.mlp.fc2 = layer
    layer.tp_rank, layer.tp_size = tp - 1, tp
    layer.input_size_per_partition = 4 // tp
    layer._packed_weight_shape = (2, 4 // tp)
    layer.weight_codes = torch.zeros(2, 2 // tp, dtype=torch.uint8)
    monkeypatch.setattr(checkpoint, "BLOCK_COUNTS", [("transformer_blocks", 1)])
    monkeypatch.setattr(checkpoint, "TARGET_DIMS", {"ff.net.2": (4, 2)})
    monkeypatch.setattr(vllm.distributed, "tensor_model_parallel_all_reduce", lambda partial: partial + 3)
    tensors = {
        "transformer_blocks.0.ff.net.2.lora_A.weight": torch.tensor([[1, 2, 3, 4]] * 2),
        "transformer_blocks.0.ff.net.2.lora_B.weight": torch.eye(2),
    }
    assert checkpoint.install_writer_correction(model, tensors, {"rank": 1}) == 1
    result = layer.sparkstreamer_writer(torch.ones(1, 4 // tp))
    assert result.tolist() == [[10, 10]]


def test_explicit_native_and_fp8_weight_cache(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    device = torch.device("cuda")
    assert quantization._select_backend(device, "auto") == "fp8"
    with pytest.raises(ValueError, match="native"):
        quantization._select_backend(device, "native")
    layer = nn.Module()
    layer.weight_codes = torch.zeros(2, 32, dtype=torch.uint8)
    layer.weight_scales = torch.full((2, 1), 127, dtype=torch.uint8)
    w, scale = quantization.prepare_fp8_weight(layer, rowwise=True)
    assert scale.shape == (1, 2)
    assert quantization.prepare_fp8_weight(layer, rowwise=True)[0] is w
    assert quantization.prepare_fp8_weight(layer, rowwise=False)[1].ndim == 0


@pytest.mark.parametrize("fallback", ["dense", "torch"])
def test_cpu_attention_fallback(fallback):
    x = torch.ones(1, 1, 64, 128, dtype=torch.bfloat16)
    cfg = rola.SparkARServingRoLaConfig(enabled=True, provider="triton", fallback=fallback)
    out = rola.dispatch_sparse_attention(
        x,
        x,
        x,
        torch.zeros(1, 1, 1, 1, dtype=torch.bool),
        config=cfg,
        prefix_rows=0,
        current_key_start=0,
    )
    torch.testing.assert_close(out, x if fallback == "dense" else torch.zeros_like(x))


def test_parent_minimax_adaln_cache_and_removed_dead_symbols(monkeypatch):
    import vllm.distributed

    from vllm_omni.diffusion.cache.exact_projection_cache import tensor_digest
    from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache

    assert not hasattr(config.SparkStreamerConfig(), "qat_cache_dequant")
    assert not hasattr(checkpoint, "require_supported_audio")
    assert not hasattr(block_sparse, "route_maxk")
    assert not hasattr(transformer, "_AdalnProjectionCache")
    assert not hasattr(transformer, "install_adaln_precompute")

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1)
    linear = nn.Linear(2, 2, bias=False)
    calls = 0

    def compute():
        nonlocal calls
        calls += 1
        return linear(x)

    x = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=8)
    digest = tensor_digest(x)
    with torch.no_grad():
        cache.prepare(x, key=digest)
        out1 = cache.project("blocks.0.adaln_proj.linear", linear, x, compute)
        cache.prepare(x, key=digest)
        out2 = cache.project("blocks.0.adaln_proj.linear", linear, x, compute)
    torch.testing.assert_close(out1, out2)
    assert calls == 1 and cache.hits == 1
    assert cache._bytes == 8


def test_minimax_mlp_disables_fc1_swiglu_when_hooks_attached(monkeypatch):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks_mod

    monkeypatch.setattr(blocks_mod, "fc1_swiglu_supported", lambda x, w: True)
    mlp = object.__new__(blocks_mod.MiniMaxH3MLP)
    nn.Module.__init__(mlp)
    fc1 = nn.Linear(4, 8, bias=False)
    fc1.quant_method = UnquantizedLinearMethod()  # type: ignore[attr-defined]
    mlp.fc1 = fc1  # type: ignore[assignment]
    x = torch.zeros(2, 4)

    assert mlp._fuse_fc1_swiglu(x) is True
    handle = fc1.register_forward_hook(lambda m, a, o: o)
    try:
        assert mlp._fuse_fc1_swiglu(x) is False
    finally:
        handle.remove()
    pre_handle = fc1.register_forward_pre_hook(lambda m, a: a)
    try:
        assert mlp._fuse_fc1_swiglu(x) is False
    finally:
        pre_handle.remove()
    assert mlp._fuse_fc1_swiglu(x) is True


def test_minimax_adaln_offload_allows_qat_mixed_config_only(monkeypatch):
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3AdalnProj

    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    arch = SimpleNamespace(hidden_size=4, time_embed_dim=4)
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=1024, offload_weights=True)
    proj = MiniMaxH3AdalnProj(
        arch,  # type: ignore[arg-type]
        2 * 4 * 1,
        quantization.QATMixedConfig(),
        expand_ratio=2,
        modality_num=1,
        prefix="blocks.0.adaln_proj",
        adaln_cache=cache,
    )
    assert proj.linear is not None
    assert proj.linear.weight.device.type == "cpu"
    assert isinstance(proj.linear.quant_method, UnquantizedLinearMethod)

    with pytest.raises(ValueError, match="unquantized BF16"):
        MiniMaxH3AdalnProj(
            arch,  # type: ignore[arg-type]
            2 * 4 * 1,
            SimpleNamespace(),  # type: ignore[arg-type]
            expand_ratio=2,
            modality_num=1,
            prefix="blocks.0.adaln_proj",
            adaln_cache=cache,
        )


def test_qat_config_gemm_backend_rocm_and_blackwell_guards(monkeypatch):
    cfg = quantization.QATMixedConfig(gemm_backend="emulate")
    config.apply_runtime_config(config.SparkStreamerConfig())
    layer = nn.Linear(32, 8, bias=False)
    from vllm.model_executor.layers.linear import LinearBase

    monkeypatch.setattr(quantization, "LinearBase", (LinearBase, nn.Linear))
    method = cfg.get_quant_method(layer, "blocks.0.attn.qkv_proj")
    assert isinstance(method, quantization.QATMXFP8LinearMethod)
    assert method.gemm_backend == "emulate"

    assert quantization.native_supported(torch.device("cpu")) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert quantization._select_backend(torch.device("cuda"), "fp8") == "fp8"
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    assert quantization.native_supported(torch.device("cuda")) is False
    assert quantization.fp8_hopper_supported(torch.device("cuda")) is False
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        quantization._select_backend(torch.device("cuda"), "auto")


def test_window_rotary_cache_bounded_and_triton_fallback():
    attention.reset_window_rotary_cache()

    def fake_rope(pos: torch.Tensor) -> torch.Tensor:
        return torch.zeros((pos.shape[1], 16), dtype=torch.float32)

    for text_len in range(1, attention._MAX_WINDOW_ROTARY_ENTRIES + 5):
        layout = transformer.build_layout(
            torch.zeros(text_len, dtype=torch.long),
            num_video_latents=5,
            latent_height=2,
            latent_width=2,
            num_audio_latents=2,
        )
        ctx = attention.SparkARAttentionContext(
            layout=layout,
            viewmats=torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 6, 1, 1),
            intrinsics=torch.eye(3).reshape(1, 1, 3, 3).repeat(1, 6, 1, 1),
            chunk_index=0,
            cache=runtime.SparkARServingKVCache(1),
        )
        attention.prepare_sparkar_rotaries(ctx, fake_rope)
    assert len(attention._WINDOW_ROTARY_CACHE) <= attention._MAX_WINDOW_ROTARY_ENTRIES
    attention.reset_window_rotary_cache()
    assert len(attention._WINDOW_ROTARY_CACHE) == 0

    x = torch.ones(1, 1, 64, 128, dtype=torch.float32)
    cfg = rola.SparkARServingRoLaConfig(enabled=True, provider="triton", fallback="dense")
    out = rola.dispatch_sparse_attention(
        x,
        x,
        x,
        torch.zeros(1, 1, 1, 1, dtype=torch.bool),
        config=cfg,
        prefix_rows=0,
        current_key_start=0,
    )
    torch.testing.assert_close(out, x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_spark_ar_video_vae_and_streaming_decoder_cpu_dtypes(dtype):
    from PIL import Image

    class _FakePosterior:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        def sample(self, generator=None) -> torch.Tensor:
            return self.tensor

    class _Cfg(dict):
        def __getattr__(self, name: str):
            return self[name]

    class _FakeDiffusersVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Conv3d(3, 24, kernel_size=1, dtype=dtype)
            self.decoder = nn.Conv3d(24, 3, kernel_size=1, dtype=dtype)
            self.post_quant_conv = nn.Identity()
            self.temporal_compression_ratio = 4
            self.spatial_compression_ratio = 16
            self.tokens_chunk_size = 5
            self.token_overlap = 2
            self.frame_pre_padding = 3
            self.frame_overlap = 5
            self.isolated_last_frame = False
            self.use_tiling = True
            self.config = _Cfg(
                latent_channels=24,
                latents_mean=[0.0] * 24,
                latents_std=[1.0] * 24,
                token_drop=3,
                clip_length=17,
            )

        def encode(self, x: torch.Tensor, return_dict: bool = False):
            assert x.dtype == dtype
            b, _, t, h, w = x.shape
            out = self.encoder(x)[:, :, :, : h // 16, : w // 16]
            return (_FakePosterior(out),)

        def decode(self, z: torch.Tensor, return_dict: bool = False):
            assert z.dtype == dtype
            return (self.decoder(z),)

        def _decode_clip(self, z: torch.Tensor) -> torch.Tensor:
            assert z.dtype == dtype
            out = self.decoder(z)
            return out.repeat_interleave(4, dim=2)

        def _blend(self, a: torch.Tensor, b: torch.Tensor, overlap: int, dim: int = -3) -> torch.Tensor:
            return b

    model = _FakeDiffusersVAE()
    wrapper = vae.SparkARVideoVAE(model)  # type: ignore[arg-type]
    anchor = wrapper.encode_image(Image.new("RGB", (32, 32)), height=32, width=32)
    assert anchor.shape == (1, 96)
    decoded = wrapper.decode_latent(torch.zeros(1, 24, 2, 2, 2))
    assert decoded.shape == (1, 3, 2, 2, 2)

    decoder = vae.SparkARStreamingDecoder(wrapper, device="cpu")
    state = vae.SparkARDecodeState(session_id="s1", max_frames=22)
    assert decoder.push(state, torch.zeros(1, 24, 5, 2, 2)) is None
    tail = decoder.flush(state)
    assert tail is not None and tail.shape == (1, 3, 17, 2, 2)


def test_static_adapter_warns_when_checkpoint_declares_qat(monkeypatch, caplog):
    model = nn.Module()
    block = nn.Module()
    model.blocks = nn.ModuleList([block])
    block.mlp = nn.Module()
    layer = nn.Linear(4, 2, bias=False, dtype=torch.bfloat16)
    block.mlp.fc2 = layer
    monkeypatch.setattr(checkpoint, "BLOCK_COUNTS", (("transformer_blocks", 1),))
    monkeypatch.setattr(checkpoint, "TARGET_DIMS", {"ff.net.2": (4, 2)})
    adapter = checkpoint.Stage2Adapter(
        tensors={
            "transformer_blocks.0.ff.net.2.lora_A.weight": torch.zeros(2, 4, dtype=torch.bfloat16),
            "transformer_blocks.0.ff.net.2.lora_B.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
        },
        manifest={},
        step=1,
        rank=2,
        alpha=2,
        qat={"weight_format": "mxfp8"},
    )
    with caplog.at_level("WARNING", logger=checkpoint.logger.name):
        summary = checkpoint.install_static_adapter(model, adapter)
    assert summary == {"sidecar": 1}
    assert any("sparkstreamer_merged_transformer" in rec.getMessage() for rec in caplog.records)


@torch.no_grad()
def test_attention_honors_cache_history_chunks_over_global():
    def rope(positions: torch.Tensor) -> torch.Tensor:
        inv_freq = 10000 ** -(torch.arange(16, dtype=torch.float32) / 16)
        half = (positions[0].float().unsqueeze(-1) * inv_freq).flatten(1)
        return torch.cat((half, half), dim=-1)

    assert runtime.HISTORY_CHUNKS == 5
    cache = runtime.SparkARServingKVCache(1, history_chunks=2)
    heads = 2
    for chunk in range(3):
        cache.stage(0, chunk, torch.zeros(1, 5, heads, 128), torch.zeros(1, 5, heads, 128))
        cache.commit_chunk(chunk)
    layout = transformer.build_layout(
        torch.tensor([1, 0]), num_video_latents=5, latent_height=2, latent_width=2, num_audio_latents=0
    )
    views = torch.eye(4).repeat(1, 21, 1, 1)
    intrinsics = torch.eye(3).repeat(1, 21, 1, 1)
    control = attention.prepare_sparkar_rotaries(
        attention.SparkARAttentionContext(layout, views, intrinsics, chunk_index=3, cache=cache),
        rope,
    )
    rows = int(layout.sequence_length)
    q = torch.randn(1, rows, heads, 128)
    out = attention.sparkar_rollout_attention(q, q, q, control=control, layer=0)
    assert out.shape == (1, rows, heads, 128)
    assert torch.isfinite(out).all()


def test_rola_triton_rejects_invalid_block_size_and_non_cuda():
    cuda_q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(1, 2, 64, 128))
    assert rola._use_triton(cuda_q, rola.SparkARServingRoLaConfig(enabled=True, block_size=64)) is True  # type: ignore[arg-type]
    for bad_block in (8, 48):
        bad_cfg = rola.SparkARServingRoLaConfig(enabled=True, block_size=bad_block, provider="triton", fallback="error")
        assert rola._use_triton(cuda_q, bad_cfg) is False  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="no sparse kernel"):
            rola.dispatch_sparse_attention(
                cuda_q,  # type: ignore[arg-type]
                cuda_q,  # type: ignore[arg-type]
                cuda_q,  # type: ignore[arg-type]
                torch.ones(1, 2, 1, 1, dtype=torch.bool),
                config=bad_cfg,
                prefix_rows=0,
                current_key_start=0,
            )
    x = torch.zeros(1, 1, 16, 64, dtype=torch.bfloat16)
    lut = torch.zeros(1, 1, 1, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="power of 2"):
        block_sparse.block_sparse_attention_lut(x, x, x, lut, maxk=1, block_size=48)
    with pytest.raises(RuntimeError, match="CUDA"):
        block_sparse.block_sparse_attention_lut(x, x, x, lut, maxk=1, block_size=16)


def test_config_propagates_rola_checkpoint_and_split_rola_and_dead_symbols_removed():
    cfg = config.SparkStreamerConfig.from_model_config(
        {
            "sparkstreamer_rola_checkpoint_path": "/tmp/rola.safetensors",
            "sparkstreamer_sgf_plus_split_rola": True,
        }
    )
    overrides = cfg.to_model_config_overrides()
    assert overrides["sparkstreamer_rola_checkpoint_path"] == "/tmp/rola.safetensors"
    assert overrides["sparkstreamer_sgf_plus_split_rola"] is True
    assert not hasattr(checkpoint, "build_correction")
    assert not hasattr(quantization, "mxfp8_rows")
    assert not hasattr(quantization, "decode_nvfp4")
    assert not hasattr(quantization, "mxfp8_gemm_via_fp8")


def test_fp8_linear_cached_propagates_oom_and_caches_per_device(monkeypatch):
    monkeypatch.setattr(quantization, "_FP8_MM_MODES", {})
    layer = nn.Module()
    layer.weight_codes = torch.zeros(4, 32, dtype=torch.uint8)
    layer.weight_scales = torch.full((4, 1), 127, dtype=torch.uint8)
    x = torch.ones(2, 32, dtype=torch.bfloat16)
    key = quantization._fp8_mode_key(x.device)

    # First-call OOM must propagate without mutating cached mode.
    def raise_oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(torch, "_scaled_mm", raise_oom)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="out of memory"):
        quantization.fp8_linear_cached(x, layer, out_dtype=torch.bfloat16)
    assert key not in quantization._FP8_MM_MODES

    # Generic CUDA execution error must also propagate without mutating mode.
    def raise_cuda_err(*args, **kwargs):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(torch, "_scaled_mm", raise_cuda_err)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        quantization.fp8_linear_cached(x, layer, out_dtype=torch.bfloat16)
    assert key not in quantization._FP8_MM_MODES

    # Unsupported rowwise scale layout falls back to tensor scaling and caches per device key.
    calls: list[int] = []

    def rowwise_unsupported(a, b, *, scale_a, scale_b, out_dtype):
        calls.append(scale_b.ndim)
        if scale_b.ndim > 0:
            raise RuntimeError("scale_a and scale_b must be scalar tensors for _scaled_mm")
        return torch.ones(a.shape[0], b.shape[1], dtype=out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", rowwise_unsupported)
    out = quantization.fp8_linear_cached(x, layer, out_dtype=torch.bfloat16)
    assert out.shape == (2, 4)
    assert calls == [2, 0]
    assert quantization._FP8_MM_MODES[key] == "tensor"

    # Once locked to tensor mode, a later OOM propagates and does not switch to flashinfer.
    monkeypatch.setattr(torch, "_scaled_mm", raise_oom)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="out of memory"):
        quantization.fp8_linear_cached(x, layer, out_dtype=torch.bfloat16)
    assert quantization._FP8_MM_MODES[key] == "tensor"

    # A different device key stays independent of the cached CPU decision.
    other_key = ("cuda", 1, (9, 0))
    assert other_key not in quantization._FP8_MM_MODES


def test_checkpoint_resolve_stage_and_steps_contract():
    plain = SimpleNamespace(kind="stage2", sgf_plus=None)
    sgf_plus = SimpleNamespace(kind="stage2", sgf_plus={"version": "h3-sgf-plus.v1"})
    bad_kind = SimpleNamespace(kind="stage1r", sgf_plus=None)

    assert checkpoint.resolve("auto", adapter=None).stage == "5"
    assert checkpoint.resolve("auto", adapter=None, has_writer=True).stage == "6"
    assert checkpoint.resolve("auto", adapter=plain).stage == "5"
    assert checkpoint.resolve("auto", adapter=sgf_plus).stage == "6"
    assert checkpoint.resolve("5", adapter=plain, steps=4).steps == 4
    assert checkpoint.resolve("6", adapter=sgf_plus, steps=4).writer is True

    for kwargs in (
        {"stage": "2", "adapter": plain},
        {"stage": "5", "adapter": sgf_plus},
        {"stage": "6", "adapter": plain},
        {"stage": "6", "adapter": None},
        {"stage": "auto", "adapter": bad_kind},
        {"stage": "5", "adapter": plain, "steps": 3},
        {"stage": "5", "adapter": plain, "steps": True},
    ):
        with pytest.raises(ValueError):
            checkpoint.resolve(**kwargs)  # type: ignore[arg-type]


def test_load_writer_correction_validates_manifest(tmp_path):
    import json

    from safetensors.torch import save_file

    save_file({"w": torch.zeros(2, 2)}, str(tmp_path / "writer_correction.safetensors"))

    (tmp_path / "manifest.json").write_text(json.dumps({"schema": checkpoint.SGF_PLUS_WRITER_SCHEMA, "rank": 4}))
    tensors, manifest = checkpoint.load_writer_correction(tmp_path)
    assert manifest["rank"] == 4
    assert "w" in tensors

    for bad_manifest in (
        {"schema": "wrong.schema.v1", "rank": 4},
        {"schema": checkpoint.SGF_PLUS_WRITER_SCHEMA, "rank": 0},
        {"schema": checkpoint.SGF_PLUS_WRITER_SCHEMA, "rank": -2},
        {"schema": checkpoint.SGF_PLUS_WRITER_SCHEMA, "rank": True},
        {"schema": checkpoint.SGF_PLUS_WRITER_SCHEMA, "rank": "4"},
    ):
        (tmp_path / "manifest.json").write_text(json.dumps(bad_manifest))
        with pytest.raises(ValueError):
            checkpoint.load_writer_correction(tmp_path)
