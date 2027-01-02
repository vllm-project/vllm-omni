# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU parity tests for MAGI-2. No checkpoint required."""

import sys
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2 import modeling as model
from vllm_omni.diffusion.models.magi2.configuration import Magi2MoEConfig
from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe, norm_rope
from vllm_omni.diffusion.models.magi2.sparse import get_sparse_attention

pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.core_model,
    *hardware_marks(res={"npu": "A2"}, num_cards=1),
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]


@pytest.fixture(autouse=True)
def _npu(monkeypatch):
    if not torch.npu.is_available():
        pytest.skip("Requires an NPU")
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    torch.manual_seed(42)


def test_base_npu_kernel_selection(monkeypatch):
    x = torch.ones(1, dtype=torch.bfloat16, device="npu")
    assert model._use_npu_kernels(x)
    assert not model._use_npu_kernels(x.cpu())
    assert not model._use_npu_kernels(x.float())
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    assert not model._use_npu_kernels(x)


@pytest.fixture
def _mx_device():
    from vllm_omni.platforms.npu import is_a5

    if not is_a5():
        pytest.skip("MX requires Ascend A5")


@pytest.mark.parametrize("fp4", [False, True])
@torch.inference_mode()
def test_mx_expert_weight_bytes(_mx_device, fp4):
    from vllm_omni.diffusion.models.magi2.layers.npu.mh_moe_quant import _pack_experts

    gate = torch.zeros(9, 4, 96, dtype=torch.bfloat16)[:, :2]
    gate[..., :8] = torch.tensor([0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 7.25])
    gate[..., 64] = torch.finfo(torch.float32).tiny
    layer = torch.nn.Module()
    _pack_experts(layer, "gate", gate, fp4=fp4)

    expected = torch.zeros(48 if fp4 else 96, dtype=torch.uint8)
    codes = [0x80, 0x20, 0x42, 0x74] if fp4 else [0x00, 0x80, 0x50, 0x5C, 0x62, 0x66, 0x6A, 0x76]
    expected[: len(codes)] = torch.tensor(codes, dtype=torch.uint8)
    expected[32 if fp4 else 64] = 0x02 if fp4 else 0x38
    scales = torch.tensor([127 if fp4 else 122, 1, 1], dtype=torch.uint8)
    assert torch.equal(layer.gate, expected.expand(9, 2, -1))
    assert torch.equal(layer.gate_scale, scales.expand(9, 2, -1))


@pytest.mark.parametrize("num_modality", [1, 3])
@torch.no_grad()
def test_grouped_mx_projection_with_empty_modality(_mx_device, num_modality):
    from vllm_omni.diffusion.models.magi2.layers.npu.linear_quant import finalize_mx_projections

    modalities = torch.tensor([0] * 32 + [2] * 17, device="npu")
    sizes = model.ForwardContext(modalities, len(modalities), [len(modalities)]).sizes
    assert sizes == [32, 0, 17]
    assert sizes.group_size.dtype == torch.int32 and sizes.npu_group_counts.dtype == torch.int64
    splits = (256, 128, 128)
    attention = SimpleNamespace(
        linear_qkv=model.Magi2GroupedLinear(256, 512, num_modality, parallel_mode="column", splits=splits),
        linear_proj=model.Magi2GroupedLinear(512, 256, num_modality, parallel_mode="row"),
        linear_g=model.Magi2GroupedLinear(256, 8, num_modality, dtype=torch.float32),
    )
    references = []
    for layer in (attention.linear_qkv, attention.linear_proj):
        layer.weight.normal_(0, 0.02)
        x = torch.randn(len(modalities), layer.in_features, dtype=torch.bfloat16, device="npu")
        references.append((layer, x, layer.npu()(x, sizes)))
        layer.cpu()

    with torch.inference_mode():
        finalize_mx_projections(SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
    assert attention.linear_g.quant_method is None and attention.linear_g.weight.dtype == torch.float32
    assert attention.linear_qkv.qkv_splits == splits and attention.linear_proj.parallel_mode == "row"
    for layer, x, expected in references:
        assert layer.quant_method is not None
        assert not layer.weight.is_inference() and not layer.weight_scale.is_inference()
        assert not layer.state_dict()
        output = layer.npu()(x, sizes)
        assert layer(x[:0], sizes).shape == (0, layer.out_features)
        assert output.dtype == expected.dtype == torch.bfloat16
        assert (output.float() - expected).norm() / expected.float().norm() < 0.06
        doubled_scale = layer.weight_scale.view(torch.uint8) + 1
        layer.weight_scale = doubled_scale.view(layer.weight_scale.dtype)
        assert torch.equal(layer(x, sizes), output * 2)
        layer.weight = torch.zeros_like(layer.weight)
        assert not torch.count_nonzero(layer(x, sizes))


@pytest.mark.parametrize("window", [0, 31])
@torch.inference_mode()
def test_base_attention(monkeypatch, window):
    q = torch.randn(139, 8, 128).bfloat16()
    k, v = torch.randn(2, 139, 1, 128).bfloat16()
    sinks = torch.linspace(-5, 9, 8)

    def attend(q, k, v, sinks):
        if window:
            return get_sparse_attention(q, k, v, sinks, 133, window=window, video_rows=118)
        return model.attention_with_sinks(q, k, v, sinks, 133)

    expected = attend(q, k, v, sinks)
    tensors = [t.npu() for t in (q, k, v, sinks)]
    with monkeypatch.context() as patch:
        patch.setattr(model, "_torch_attention_with_lse", lambda *args: pytest.fail("unexpected reference path"))
        actual = attend(*tensors).cpu()
    torch.testing.assert_close(actual, expected, atol=0.006, rtol=0.02)
    assert not actual[133:].count_nonzero()
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    assert not model._use_npu_kernels(tensors[0])


@torch.inference_mode()
def test_base_local_experts(monkeypatch):
    config = Magi2MoEConfig(num_heads=2, num_experts=16, top_k=8, expert_intermediate_size=2048)
    moe = model.Magi2MultiHeadMoE(1024, config).npu()
    for param in moe.parameters():
        param.normal_(0, 0.02)
    x = torch.randn(33, 2, 512, device="npu").bfloat16()
    expected = moe._experts_reference(x, *moe._route(x)).float()
    monkeypatch.setattr(moe, "_experts_reference", lambda *args: pytest.fail("unexpected reference path"))
    actual = moe(x.flatten(1)).view_as(x)
    assert (actual.float() - expected).norm() / expected.norm() < 0.015


@torch.inference_mode()
def test_base_swiglu7_layout():
    x = torch.randn(129, 4096, device="npu", dtype=torch.bfloat16) * 5
    torch.testing.assert_close(mh_moe._swiglu7(x), model.swiglu7(x).to(x.dtype), rtol=0.008, atol=1e-5)


@torch.inference_mode()
def test_base_packed_experts_use_current_dlo_weights(mocker):
    import torch_npu

    config = Magi2MoEConfig(num_heads=2, num_experts=16, top_k=8, expert_intermediate_size=2048)
    moe = model.Magi2MultiHeadMoE(1024, config).npu()
    for param in moe.parameters():
        param.normal_(0, 0.02)
    x = torch.randn(33, 1024, device="npu", dtype=torch.bfloat16)
    forward = mocker.spy(mh_moe, "npu_mh_moe_forward")
    grouped_matmul = mocker.spy(torch_npu, "npu_grouped_matmul")
    clipped = mocker.spy(torch_npu, "npu_clipped_swiglu")
    assert moe(x).count_nonzero()
    forward.assert_called_once()
    weights = forward.call_args.kwargs
    assert weights["w_up"] is None
    assert weights["w_gate"].data_ptr() == moe.W_gate_up.data_ptr()
    assert weights["w_down"].data_ptr() == moe.W_down.data_ptr()
    assert grouped_matmul.call_count == 2
    clipped.assert_called_once()

    # Simulate DLO rebinding the same module to a different weight buffer.
    moe.W_down.data = torch.zeros_like(moe.W_down)
    assert not moe(x).count_nonzero()


@torch.inference_mode()
def test_routed_experts_chunking(monkeypatch):
    config = Magi2MoEConfig(num_heads=2, num_experts=16, top_k=8, expert_intermediate_size=2048)
    moe = model.Magi2MultiHeadMoE(1024, config).npu()
    for param in moe.parameters():
        param.normal_(0, 0.02)
    x = torch.randn(257, 2, 512, device="npu", dtype=torch.bfloat16)
    expected = mh_moe.routed_experts(moe, x)
    route = moe._route
    sizes = []

    def checked(rows):
        sizes.append(rows.shape[0])
        return route(rows)

    monkeypatch.setattr(moe, "_route", checked)
    monkeypatch.setattr(moe, "chunk_rows", 128)
    for length, chunks in [(0, []), (128, [128]), (129, [65, 64]), (256, [128, 128]), (257, [86, 86, 85])]:
        sizes.clear()
        actual = mh_moe.routed_experts(moe, x[:length])
        assert sizes == chunks
        torch.testing.assert_close(actual, expected[:length], rtol=0.016, atol=1e-3)


@pytest.mark.parametrize("groups", [1, 3])
@torch.inference_mode()
def test_base_qkv_modality_order(groups, monkeypatch):
    # Audio is empty. Both ends of the sequence contain text.
    modalities = torch.tensor([2, 0, 2, 0, 0, 0, 2], device="npu")
    ctx = model.ForwardContext(modalities, 7, [7])
    rope = torch.randn(7, 96, device="npu")
    attention = model.Magi2Attention(model.Magi2Config(), groups).npu()
    for p in attention.parameters():
        p.normal_(mean=1 if p.ndim == 1 else 0, std=0.02)
    x = torch.randn(7, 6144, device="npu").bfloat16()
    with monkeypatch.context() as patch:
        patch.setattr(model, "_npu_kernels_enabled", lambda: False)
        expected = attention._inputs(x, rope, ctx)
    monkeypatch.setattr(model, "rms_norm", lambda *args: pytest.fail("unexpected reference norm"))
    actual = attention._inputs(x, rope, ctx)
    assert [t.shape[1] for t in actual[:3]] == [64, 8, 8]
    for result, ref in zip(actual, expected, strict=True):
        assert (result.float() - ref.float()).norm() / ref.float().norm() < 0.01

    with monkeypatch.context() as patch:
        patch.setattr(norm_rope, "npu_fused_norm_rope_supported", lambda *args: False)
        fallback = attention._inputs(x, rope, ctx)

    # Bypass only the packed QKV branch so the original order still uses NPU RMSNorm.
    packed_width = attention.q_size + 2 * attention.kv_size
    use_npu = model._use_npu_kernels
    monkeypatch.setattr(model, "_use_npu_kernels", lambda t: t.shape[-1] != packed_width and use_npu(t))
    original = attention._inputs(x, rope, ctx)
    for outputs in (actual, fallback):
        for result, ref in zip(outputs, original, strict=True):
            assert torch.equal(result.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))


@torch.inference_mode()
def test_base_rank_local_dlo():
    from tests.diffusion.models.magi2.test_magi2_model import _inputs, _oracle
    from tests.diffusion.models.magi2.test_magi2_weights import _pipeline
    from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _Magi2StagedComponent
    from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadBackend

    device = torch.device("npu", torch.npu.current_device())
    args = tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in _inputs())
    transformer = _oracle().to(device)
    expected = transformer(*args)
    pipeline = _pipeline(transformer.cpu())
    for name in pipeline._offload_plan.on_demand_component_paths:
        setattr(pipeline, name, _Magi2StagedComponent(torch.nn.Identity(), device, pin_memory=False))
    config = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE, dlo_use_allgather=False, dlo_resident_layers=0
    )
    backend = DistributedLayerwiseOffloadBackend(config, device)
    backend.enable(pipeline)
    try:
        # Cross the last-to-first prefetch boundary twice.
        for _ in range(3):
            torch.testing.assert_close(transformer(*args), expected, rtol=0, atol=0)
    finally:
        backend.shutdown()


@torch.inference_mode()
def test_pinned_cache_with_zero_residency(tmp_path, monkeypatch):
    from tests.diffusion.offloader.test_dlo_mmap_cache import _build_backend

    device = torch.device("npu", torch.npu.current_device())
    pipeline, backend, expected = _build_backend(tmp_path, 36, 0, device)
    try:
        (hooks,) = backend._all_hook_groups
        assert sum(bool(h.cpu_shards) for h in hooks) == 2
        for hook in hooks[:2]:
            assert all(t.is_pinned() for t in hook.cpu_shards.values())
            monkeypatch.setattr(hook, "_stage_mmap_sources", lambda slot: pytest.fail("cache miss"))
        outputs = []
        for _ in range(3):
            for block in pipeline.transformer.blocks:
                outputs.append(block())
        for (bank, bias), (ref, ref_bias) in zip(outputs, expected * 3, strict=True):
            assert torch.equal(bank.cpu(), ref)
            assert torch.equal(bias.cpu(), ref_bias)
    finally:
        backend.shutdown()


@pytest.mark.parametrize(
    ("hp", "local", "peer", "quantization", "expected"),
    [
        (8, True, True, None, True),
        (8, False, True, None, False),
        (8, True, False, None, False),
        (2, True, True, None, True),  # 2048 local experts
        (1, True, True, None, False),  # 16 heads exceed the D512 kernel limit
        (2, True, True, "fp8", False),
        (2, True, True, "mxfp8", False),
    ],
)
def test_mhmoe_auto_selection(monkeypatch, hp, local, peer, quantization, expected):
    from vllm_omni.diffusion.models.magi2 import attention_parallel

    moe = Magi2MoEConfig(online_fp8=quantization == "fp8", online_mxfp8=quantization == "mxfp8")
    config = model.Magi2Config(moe=moe)
    group = model.Magi2ParallelGroup(None, hp, 0)
    layout = attention_parallel.BaseParallel(group, group)
    with torch.device("meta"):
        layers = [SimpleNamespace(mlp=model.Magi2MoELayer(config, layout)) for _ in range(2)]
    assert layers[0].mlp.moe_mlp.supports_npu_experts()
    dist = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: hp, get_rank=lambda: 0)
    monkeypatch.setattr(mh_moe, "dist", dist)
    monkeypatch.setattr(mh_moe, "_mhmoe_available", lambda: local)
    monkeypatch.setattr(attention_parallel, "agree_enabled", lambda group, enabled: enabled and peer)
    mh_moe.enable_mhmoe_if_available(SimpleNamespace(layers=layers))
    assert all(block.mlp.use_mhmoe == expected for block in layers)
    if expected:
        for limit, fused in ((hp - 1, False), (hp, True), (0, True)):
            for block in layers:
                block.mlp.moe_mlp.chunk_rows = limit
            mh_moe.enable_mhmoe_if_available(SimpleNamespace(layers=layers))
            assert all(block.mlp.use_mhmoe == fused for block in layers)
        # SD derives the local bank from the global rank, so a reordered group must fall back.
        dist.get_rank = lambda: 1
        mh_moe.enable_mhmoe_if_available(SimpleNamespace(layers=layers))
        assert not any(block.mlp.use_mhmoe for block in layers)


def test_mhmoe_requires_compatible_sd(monkeypatch):
    monkeypatch.setattr(mh_moe, "is_a5", lambda: True)
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    assert not mh_moe._mhmoe_available()
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_mhmoe=lambda: None))
    assert not mh_moe._mhmoe_available()


@torch.no_grad()
def test_mhmoe_projection_routing_and_chunk_parity(monkeypatch):
    if not mh_moe._mhmoe_available():
        pytest.skip("Requires Ascend 950 and MindIE-SD with D512 BF16 support")
    from mindiesd import fused_mhmoe, prepare_mhmoe_weights

    config = model.Magi2Config(
        hidden_size=768,
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=16,
            split_merge_intermediate_size=1024,
            shared_expert_intermediate_size=256,
            modality_specific_expert_intermediate_size=256,
        ),
    )
    layer = model.Magi2MoELayer(config).npu()
    for name, param in layer.named_parameters():
        if not name.startswith("pre_norm."):
            param.normal_(0, param.shape[-1] ** -0.5)
    moe = layer.moe_mlp
    moe.router.expert_bias.normal_(0, 0.1)
    x = torch.randn(129, 768, dtype=torch.bfloat16, device="npu")
    ctx = model.ForwardContext(torch.tensor([0] * 64 + [1] * 12 + [2] * 53, device="npu"), len(x), [len(x)])
    transformer = SimpleNamespace(layers=[SimpleNamespace(mlp=layer)])
    expected = layer(x, ctx)
    calls = []
    prepared = []

    def prepare(**kwargs):
        weights = prepare_mhmoe_weights(**kwargs)
        prepared.append(weights)
        return weights

    def checked(rows, weights, *, modality_group_sizes, token_state):
        assert weights is prepared[-1]
        assert weights.config.hidden_size == 768
        assert weights.config.route_scale == moe.route_scale
        assert token_state is None
        calls.append(modality_group_sizes)
        return fused_mhmoe(rows, weights, modality_group_sizes=modality_group_sizes, token_state=token_state)

    monkeypatch.setattr("mindiesd.prepare_mhmoe_weights", prepare)
    monkeypatch.setattr("mindiesd.fused_mhmoe", checked)
    mh_moe.enable_mhmoe_if_available(transformer)
    monkeypatch.setattr(moe, "chunk_rows", 64)
    actual = layer(x, ctx)
    assert len(prepared) == 1
    assert calls == [(43, 0, 0), (21, 12, 10), (0, 0, 43)]
    assert torch.isfinite(actual).all()
    assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.015
    # DLO can refill the slot through a different tensor with its own version.
    weight = moe.router.weight
    torch.empty(0, device=weight.device).set_(weight.untyped_storage(), 0, weight.size()).neg_()
    actual = layer(x, ctx)
    assert len(prepared) == 2
    assert calls[3:] == calls[:3]
    monkeypatch.setattr(mh_moe, "_mhmoe_available", lambda: False)
    mh_moe.enable_mhmoe_if_available(transformer)
    refilled = layer(x, ctx)
    assert not torch.equal(expected, refilled)
    assert (actual.float() - refilled.float()).norm() / refilled.float().norm() < 0.015


@pytest.mark.parametrize(("rows", "valid", "heads"), [(137, 137, 8), (145, 137, 8), (64, 0, 8), (129, 121, 16)])
@pytest.mark.parametrize("cap_bytes", [1, 16384, model._NPU_SCALE_CHUNK_BYTES])
@torch.inference_mode()
def test_scale_sink_npu_chunked_bit_exact(monkeypatch, rows, valid, heads, cap_bytes):
    dim = 128
    q = torch.empty(rows, heads, dim, dtype=torch.bfloat16, device="npu")
    out = torch.randn(valid, heads, dim, dtype=torch.bfloat16, device="npu")
    lse = torch.randn(heads, valid, dtype=torch.float32, device="npu")
    sinks = torch.linspace(-5, 9, heads, dtype=torch.float32, device="npu")

    weight = torch.sigmoid(lse.float().T - sinks.float())
    expected = (out.float() * weight[..., None]).to(q.dtype)
    if valid < rows:
        expected = torch.cat([expected, expected.new_zeros(rows - valid, heads, dim)])

    calls = 0
    orig_scale = model._scale_rows_chunked

    def spy_scale(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_scale(*args, **kwargs)

    monkeypatch.setattr(model, "_NPU_SCALE_CHUNK_BYTES", cap_bytes)
    monkeypatch.setattr(model, "_scale_rows_chunked", spy_scale)
    for deterministic in ("0", "1"):
        monkeypatch.setenv("MAGI2_DETERMINISTIC", deterministic)
        actual = model._scale_sink(out, lse, sinks, q)
        assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
    assert calls == 2


@torch.inference_mode()
def test_scale_sink_npu_bounds_peak_memory(monkeypatch):
    rows, valid, heads, dim = 65536, 65000, 8, 128
    q = torch.empty(rows, heads, dim, dtype=torch.bfloat16, device="npu")
    out = torch.randn(valid, heads, dim, dtype=torch.bfloat16, device="npu")
    lse = torch.randn(heads, valid, dtype=torch.float32, device="npu")
    sinks = torch.randn(heads, dtype=torch.float32, device="npu")

    def measure(*, use_eager_fallback: bool) -> tuple[torch.Tensor, int]:
        with monkeypatch.context() as patch:
            if use_eager_fallback:
                patch.setattr(torch.compiler, "is_compiling", lambda: True)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()
            base = torch.npu.memory_allocated()
            res = model._scale_sink(out, lse, sinks, q)
            torch.npu.synchronize()
            return res, torch.npu.max_memory_allocated() - base

    unchunked, peak_unchunked = measure(use_eager_fallback=True)
    chunked, peak_chunked = measure(use_eager_fallback=False)
    assert torch.equal(chunked.contiguous().view(torch.int16), unchunked.contiguous().view(torch.int16))
    out_bytes = rows * heads * dim * q.element_size()
    weight_bytes = valid * heads * 4
    assert peak_chunked - out_bytes - weight_bytes <= model._NPU_SCALE_CHUNK_BYTES + (8 << 20)
    assert peak_unchunked - peak_chunked > (200 << 20)


@pytest.mark.parametrize("rows", [1, 137])
@pytest.mark.parametrize("cap_bytes", [1, 32768, model._NPU_SCALE_CHUNK_BYTES])
@torch.inference_mode()
def test_attention_output_npu_chunked_bit_exact(monkeypatch, rows, cap_bytes):
    cfg = model.Magi2Config(hidden_size=256, head_dim=32, num_heads_q=8, num_heads_kv=2)
    attention = model.Magi2Attention(cfg, num_modality=3).npu()
    for p in attention.parameters():
        p.normal_(0, 0.02)
    modalities = torch.randint(0, 3, (rows,), device="npu")
    ctx = model.ForwardContext(modalities, rows, [rows])
    out = torch.randn(rows, cfg.num_heads_q, cfg.head_dim, dtype=torch.bfloat16, device="npu")
    gate = torch.randn(rows, cfg.num_heads_q, dtype=torch.float32, device="npu")

    gate_sig = torch.sigmoid(gate).view(rows, cfg.num_heads_q).float()
    expected = attention.linear_proj((out[ctx.perm].float() * gate_sig[..., None]).flatten(1).bfloat16(), ctx.sizes)

    calls = 0
    orig_scale = model._scale_rows_chunked

    def spy_scale(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_scale(*args, **kwargs)

    monkeypatch.setattr(model, "_NPU_SCALE_CHUNK_BYTES", cap_bytes)
    monkeypatch.setattr(model, "_scale_rows_chunked", spy_scale)
    for deterministic in ("0", "1"):
        monkeypatch.setenv("MAGI2_DETERMINISTIC", deterministic)
        actual = attention._output(out, gate, ctx)
        assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
    assert calls == 2


@torch.inference_mode()
def test_attention_output_npu_bounds_peak_memory(monkeypatch):
    rows, heads, dim = 16384, 64, 128
    cfg = model.Magi2Config(hidden_size=heads * dim, head_dim=dim, num_heads_q=heads, num_heads_kv=8)
    with torch.device("meta"):
        attention = model.Magi2Attention(cfg, num_modality=1)
    monkeypatch.setattr(attention.linear_proj, "forward", lambda tensor, _sizes: tensor)
    out = torch.randn(rows, heads, dim, dtype=torch.bfloat16, device="npu")
    gate = torch.randn(rows, heads, dtype=torch.float32, device="npu")
    ctx = model.ForwardContext(torch.randint(0, 3, (rows,), device="npu"), rows, [rows])

    def measure(*, use_eager_fallback: bool) -> tuple[torch.Tensor, int]:
        with monkeypatch.context() as patch:
            if use_eager_fallback:
                patch.setattr(torch.compiler, "is_compiling", lambda: True)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()
            base = torch.npu.memory_allocated()
            res = attention._output(out, gate, ctx)
            torch.npu.synchronize()
            return res, torch.npu.max_memory_allocated() - base

    unchunked, peak_unchunked = measure(use_eager_fallback=True)
    chunked, peak_chunked = measure(use_eager_fallback=False)
    assert torch.equal(chunked.contiguous().view(torch.int16), unchunked.contiguous().view(torch.int16))
    out_bytes = rows * heads * dim * out.element_size()
    gate_bytes = rows * heads * 4
    assert peak_chunked - out_bytes - gate_bytes <= model._NPU_SCALE_CHUNK_BYTES + (8 << 20)
    assert peak_unchunked - peak_chunked > (500 << 20)


@torch.inference_mode()
def test_post_adapter_npu_chunks_bit_exact(monkeypatch):
    cfg = model.Magi2Config(hidden_size=128, video_in_channels=48, audio_in_channels=64)
    adapter = model.Magi2PostAdapter(cfg).npu()
    for p in adapter.parameters():
        p.normal_(0, 0.02)

    n_vid, n_aud, n_txt = 137, 73, 19
    total = n_vid + n_aud + n_txt
    modalities = torch.tensor([0] * n_vid + [1] * n_aud + [2] * n_txt, device="npu")
    modalities = modalities[torch.randperm(total, device="npu")]
    ctx = model.ForwardContext(modalities, total, [total])
    x = torch.randn(total, cfg.virtual_width, dtype=torch.bfloat16, device="npu")

    total_mem = model.current_omni_platform.get_device_total_memory(x.get_device())
    assert model._use_post_adapter_row_chunk(x) == (total_mem < (200 << 30))
    assert not model._use_post_adapter_row_chunk(x.cpu())
    with monkeypatch.context() as patch:
        patch.setattr(model.current_omni_platform, "get_device_total_memory", lambda _dev: 200 << 30)
        assert not model._use_post_adapter_row_chunk(x)

    with monkeypatch.context() as patch:
        patch.setattr(model, "_use_post_adapter_row_chunk", lambda _rows: False)
        expected = adapter(x, ctx)

    seen_chunks: list[int] = []
    orig_rms_norm = model.rms_norm

    def spy_rms_norm(rows, *args, **kwargs):
        seen_chunks.append(rows.shape[0])
        return orig_rms_norm(rows, *args, **kwargs)

    monkeypatch.setattr(model.current_omni_platform, "get_device_total_memory", lambda _dev: 64 << 30)
    monkeypatch.setattr(model, "_POST_ADAPTER_ROW_CHUNK", 64)
    monkeypatch.setattr(model, "rms_norm", spy_rms_norm)
    actual = adapter(x, ctx)

    assert seen_chunks == [64, 64, 9, 64, 9]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_post_adapter_npu_bounds_peak_memory(monkeypatch):
    cfg = model.Magi2Config()
    adapter = model.Magi2PostAdapter(cfg).npu()
    for p in adapter.parameters():
        p.normal_(0, 0.02)

    n_vid, n_aud = 20480, 1024
    total = n_vid + n_aud
    modalities = torch.cat(
        [
            torch.zeros(n_vid, dtype=torch.long, device="npu"),
            torch.ones(n_aud, dtype=torch.long, device="npu"),
        ]
    )
    ctx = model.ForwardContext(modalities, total, [total])
    x = torch.randn(total, cfg.virtual_width, dtype=torch.bfloat16, device="npu")

    def measure(chunk_enabled: bool) -> tuple[torch.Tensor, int]:
        with monkeypatch.context() as patch:
            patch.setattr(model, "_use_post_adapter_row_chunk", lambda _rows: chunk_enabled)
            patch.setattr(model, "_POST_ADAPTER_ROW_CHUNK", 4096)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()
            base = torch.npu.memory_allocated()
            res = adapter(x, ctx)
            torch.npu.synchronize()
            return res, torch.npu.max_memory_allocated() - base

    unchunked, peak_unchunked = measure(False)
    chunked, peak_chunked = measure(True)
    torch.testing.assert_close(chunked, unchunked, rtol=1e-5, atol=1e-5)
    assert peak_unchunked - peak_chunked > (2048 << 20)
