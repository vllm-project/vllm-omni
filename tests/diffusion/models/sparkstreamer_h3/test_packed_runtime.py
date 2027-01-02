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
from vllm_omni.diffusion.models.sparkstreamer_h3.ops import block_sparse, hopper_bsa, rope_prope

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
    cfg = quantization.QATMixedConfig(layer_formats={"mlp.fc1": "nvfp4"})

    block.attn.qkv_proj = QKVParallelLinear(32, 2, 2, bias=False, quant_config=cfg, prefix="blocks.0.attn.qkv_proj")
    block.mlp.fc1 = MergedColumnParallelLinear(32, [4, 4], bias=False, quant_config=cfg, prefix="blocks.0.mlp.fc1")

    weights = {}
    for leaf, width in (("weight_codes", 32), ("weight_scales", 1)):
        if diffusers:
            for i, key in enumerate("qkv"):
                weights[f"transformer_blocks.0.attn.to_{key}.{leaf}"] = torch.full((4, width), i, dtype=torch.uint8)
        else:
            rows = torch.arange(3, dtype=torch.uint8).repeat_interleave(2).repeat(2)
            weights[f"blocks.0.attn.qkv_proj.{leaf}"] = rows[:, None].expand(-1, width)
    fc = "transformer_blocks.0.ff.net.0.proj" if diffusers else "blocks.0.mlp.fc1"
    for leaf, width in (("weight_codes", 16), ("weight_scales", 2)):
        rows = torch.arange(2, dtype=torch.uint8).repeat_interleave(4)
        weights[f"{fc}.{leaf}"] = rows[:, None].expand(-1, width)
    weights[f"{fc}.weight_global_scale"] = torch.tensor(2.0)
    loaded = model.load_weights(weights.items())
    assert set(dict(model.named_parameters())) <= loaded
    n = 4 // tp
    for leaf in ("weight_codes", "weight_scales"):
        assert getattr(block.attn.qkv_proj, leaf)[:, 0].tolist() == [0] * n + [1] * n + [2] * n
        assert getattr(block.mlp.fc1, leaf)[:, 0].tolist() == ([1] * n + [0] * n if diffusers else [0] * n + [1] * n)
    assert block.mlp.fc1.weight_global_scale.item() == 2.0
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


def test_explicit_native_and_staged_fp8(monkeypatch):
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
    model = object.__new__(transformer.SparkARTransformer)
    nn.Module.__init__(model)
    model._model_config = {"sparkstreamer_offload_mode": "streaming"}
    block = nn.Module()
    block.attn = nn.Module()
    block.attn.qkv_proj = layer
    model.blocks = nn.ModuleList([block])
    monkeypatch.setattr(layer, "parameters", lambda: iter([SimpleNamespace(device=device)]))
    monkeypatch.setattr(runtime, "StreamingBlockStager", lambda *args, **kwargs: SimpleNamespace(install=lambda: None))
    model.install_block_offload(1)
    assert not hasattr(layer, "_qat_weight_cache")
    assert quantization.prepare_fp8_weight(layer, rowwise=False)[1].ndim == 0
    assert not hasattr(layer, "_qat_weight_cache")


@pytest.mark.parametrize("fallback", ["dense", "torch"])
def test_cpu_attention_fallback(fallback):
    x = torch.ones(1, 1, 64, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        assert not rope_prope.can_fuse(x, (torch.ones(64, 96),) * 2, torch.ones(1, 64, 16))
    cfg = rola.SparkARServingRoLaConfig(enabled=True, provider="triton", fallback=fallback)
    out = rola.dispatch_sparse_attention(
        x,
        x,
        x,
        torch.zeros(1, 1, 1, 1, dtype=torch.bool),
        torch.tensor([64]),
        config=cfg,
        query_padded=x,
        key_padded=x,
        prefix_rows=0,
        current_key_start=0,
    )
    torch.testing.assert_close(out, x if fallback == "dense" else torch.zeros_like(x))


def test_tma_allocator_is_scoped_and_aligned():
    allocation = hopper_bsa.triton.runtime._allocation
    slot = allocation._allocator
    token = slot.set(allocation._NULL_ALLOCATOR)
    try:
        with hopper_bsa._tma_allocator(torch.device("cpu")):
            allocator = slot.get()
            buf = allocator(17, 4096, None)
            assert buf.numel() == 17 and buf.data_ptr() % 4096 == 0
            with hopper_bsa._tma_allocator(torch.device("cpu")):
                assert slot.get() is allocator
        assert slot.get() is allocation._NULL_ALLOCATOR
    finally:
        slot.reset(token)


def test_fast_path_uses_parent_minimax_adaln_cache_and_removes_dead_symbols(monkeypatch):
    from vllm_omni.diffusion.cache.exact_projection_cache import tensor_digest
    from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache

    assert not hasattr(config.SparkStreamerConfig(), "qat_cache_dequant")
    assert "qat_cache_dequant" not in config._SINGLE_CARD_DEFAULTS
    assert not hasattr(checkpoint, "require_supported_audio")
    assert not hasattr(block_sparse, "route_maxk")
    assert not hasattr(transformer, "_AdalnProjectionCache")
    assert not hasattr(transformer, "install_adaln_precompute")

    monkeypatch.setattr(attention, "_FUSE_ROPE_PROPE", True)
    attn = SimpleNamespace(num_kv_heads=8, num_heads=8, head_dim=128)
    base_tf = SimpleNamespace(
        rola_config=rola.SparkARServingRoLaConfig(),
        _activation_dtype=torch.bfloat16,
        blocks=[SimpleNamespace(attn=attn)],
        adaln_cache=MiniMaxH3RuntimeAdalnCache(max_bytes=0),
    )
    pipe = SimpleNamespace(transformer=base_tf, _relay_steps=0, _offload_blocks=0, _adaln_offload=True)
    assert "AdaLN offload" in (attention.supported(pipe) or "")
    base_tf.adaln_cache = MiniMaxH3RuntimeAdalnCache(max_bytes=16)
    assert attention.supported(pipe) is None

    import vllm.distributed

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


def test_single_card_defaults_and_triton_switch(monkeypatch):
    raw = {
        "sparkstreamer_single_card": True,
        "sparkstreamer_h3_qat_triton": False,
        "sparkstreamer_offload_blocks": 3,
        "sparkstreamer_adaln_offload": False,
        "sparkstreamer_vae_layerwise": False,
        "sparkstreamer_encoder_layerwise": False,
    }
    cfg = config.SparkStreamerConfig.from_model_config(raw)
    assert cfg.offload_blocks == 3 and cfg.offload_mode == "streaming"
    assert not (cfg.adaln_offload or cfg.vae_layerwise or cfg.encoder_layerwise)
    assert "sparkstreamer_offload_blocks" not in config.configure_single_card(raw)["applied"]
    monkeypatch.setattr(quantization, "_QAT_TRITON_ENABLED", True)
    try:
        config.apply_runtime_config(cfg)
        assert not quantization._QAT_TRITON_ENABLED
    finally:
        config.apply_runtime_config(config.SparkStreamerConfig())


def test_host_window_preserves_instance_capacity(monkeypatch):
    monkeypatch.setattr(runtime, "HISTORY_CHUNKS", 7)
    cache = runtime.SparkARServingKVCache(1, offload=True, gpu_chunks=1)
    monkeypatch.setattr(runtime, "HISTORY_CHUNKS", 2)
    cache.layers[0] = [(0, torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1))]
    cache.chunk_index = 1

    def allocate(device, **kwargs):
        assert kwargs["max_chunks"] == 6
        raise MemoryError("stop before allocation")

    monkeypatch.setattr(runtime, "_HostWindowStager", allocate)
    with pytest.raises(MemoryError, match="stop before allocation"):
        cache.history_window(0, 1, torch.device("cuda"))


def test_vae_replicas_use_logical_devices(monkeypatch):
    devices = []

    def memory(device):
        devices.append(device)
        return (100 if device.index == 2 else 1, 100)

    platform = SimpleNamespace(
        device_type="cuda",
        get_device_count=lambda: 3,
        get_device_memory=memory,
        current_device=lambda: 0,
    )
    monkeypatch.setattr(vae, "current_omni_platform", platform)
    assert vae.replica_devices(torch.device("cuda:0"), 4, 10, 20, 1) == [torch.device("cuda:2")]
    assert devices == [torch.device("cuda:1"), torch.device("cuda:2")]
    devices.clear()
    assert vae.replica_devices(torch.device("cuda"), 4, 10, 20, 1) == [torch.device("cuda:2")]
    assert devices == [torch.device("cuda:1"), torch.device("cuda:2")]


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


def test_qat_config_gemm_backend_rocm_blackwell_and_pack_guards(monkeypatch):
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

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    weight_only = quantization.FakeQuantConfig(
        weight_format="mxfp8",
        weight_granularity="block32",
        activation_format=None,
    )
    mod = nn.Linear(32, 8, bias=False, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="matching weight/activation format"):
        quantization.install_merged_fake_quant(
            mod,
            ["transformer_blocks.0.attn.to_q"],
            [(torch.zeros(1, 32, dtype=torch.bfloat16), torch.zeros(8, 1, dtype=torch.bfloat16))],
            weight_only,
            scale=1.0,
            row_parallel=False,
            pack=True,
        )


def test_window_rotary_cache_bounded_av_cache_cpu_and_triton_fallback(monkeypatch):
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

    monkeypatch.setattr(attention, "_AV_WINDOW_CACHE", "on")
    assert attention._av_window_cache_enabled(torch.device("cpu")) is False

    x = torch.ones(1, 1, 64, 128, dtype=torch.float32)
    cfg = rola.SparkARServingRoLaConfig(enabled=True, provider="triton", fallback="dense")
    out = rola.dispatch_sparse_attention(
        x,
        x,
        x,
        torch.zeros(1, 1, 1, 1, dtype=torch.bool),
        torch.tensor([64]),
        config=cfg,
        query_padded=x,
        key_padded=x,
        prefix_rows=0,
        current_key_start=0,
    )
    torch.testing.assert_close(out, x)


def test_streaming_block_stager_restores_masters_and_registers_always_call(monkeypatch):
    block = nn.Linear(4, 4)
    restored: list[int] = []
    recorded: list[int] = []
    hook_kwargs: list[dict[str, object]] = []

    orig_reg = block.register_forward_hook

    def spy_register(hook, **kwargs):
        hook_kwargs.append(kwargs)
        return orig_reg(hook, **kwargs)

    monkeypatch.setattr(block, "register_forward_hook", spy_register)
    stager = object.__new__(runtime.StreamingBlockStager)
    stager._blocks = [block]
    stager._index = {id(block): 0}
    stager.slots = 1
    stager._slot_free = [SimpleNamespace(record=lambda s: recorded.append(1))]
    stager._stagers = [SimpleNamespace(_restore_masters=lambda: restored.append(1))]
    stager._prefetched = {0}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)

    assert stager.install() == 1
    assert hook_kwargs == [{"always_call": True}]
    stager.post_forward(block)
    assert recorded == [1] and restored == [1]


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
            self.tile_sample_min_height = 64
            self.tile_sample_min_width = 64
            self.tile_sample_min_overlap_height = 0
            self.tile_sample_min_overlap_width = 0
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

        def _split_tiles(self, size: int, min_size: int, overlap: int):
            return [0], [size], [0]

        def _stitch_tiles(self, rows, y_overlaps, x_overlaps):
            return rows[0][0]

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

    info = vae.install_tile_parallel(model, group=None, rank=0, world=4)  # type: ignore[arg-type]
    assert info is not None
    assert vae.install(SimpleNamespace(vae=wrapper, device=torch.device("cuda"))) is None
    local_out = model._decode_clip(torch.zeros(1, 24, 7, 2, 2, dtype=dtype))
    assert local_out is not None and local_out.shape == (1, 3, 7, 2, 2)

    model_r1 = _FakeDiffusersVAE()
    vae.install_tile_parallel(model_r1, group=None, rank=1, world=4)  # type: ignore[arg-type]
    assert model_r1._decode_clip(torch.zeros(1, 24, 7, 2, 2, dtype=dtype)) is None


def test_resident_for_capture_restores_hooks_before_removing(monkeypatch):
    from vllm_omni.diffusion.offloader import layerwise_backend

    events: list[str] = []
    block = nn.Linear(2, 2)
    hook = SimpleNamespace(restore_next_block=lambda: events.append("restore"))
    decoder = nn.Module()
    decoder._sparkar_layerwise_hooks = [hook]  # type: ignore[attr-defined]
    decoder._sparkar_layerwise_groups = [[block]]  # type: ignore[attr-defined]
    model = SimpleNamespace(decoder=decoder)

    monkeypatch.setattr(layerwise_backend, "remove_block_hook", lambda b: events.append("remove"))
    monkeypatch.setattr(layerwise_backend, "_install_layerwise_hook_group", lambda *a, **k: [hook])
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: None)

    with vae.resident_for_capture(model, torch.device("cpu")):  # type: ignore[arg-type]
        pass
    assert events == ["restore", "remove"]
