# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 sparse routes, caller-owned SDK lifecycle and RF label preservation."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_omni import platforms
from vllm_omni.diffusion.attention import distributed_sparse_attention as module
from vllm_omni.diffusion.attention.backends import rainfusion_attn
from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionMetadata,
    ImageTokenSpan,
    VideoTokenLayout,
    VideoTokenSpan,
)
from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionAttentionImpl, RainFusionConfig
from vllm_omni.diffusion.attention.layer import Attention, AttentionComputation, StrategyAttention
from vllm_omni.diffusion.data import MindIEParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelResources
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION, parse_reference_kv_config
from vllm_omni.diffusion.models.minimax_h3.attention import rf_reorder_hoist as helper
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reference_kv_video_layout
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence
from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache import MiniMaxH3ReferenceKVTier2State

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


@pytest.fixture
def adapter(monkeypatch):
    adapter = SimpleNamespace(metadata=AttentionMetadata(), calls=[], states=[], group=object())
    adapter.platform = SimpleNamespace(is_npu=lambda: True)
    for owner in (platforms, helper, sys.modules[Attention.__module__]):
        monkeypatch.setattr(owner, "current_omni_platform", adapter.platform)
    monkeypatch.setattr(module, "get_ulysses_mode", lambda **_: "strict")

    def new_state(**kwargs):
        state = SimpleNamespace(**kwargs)
        adapter.states.append(state)
        return state

    def distributed_attention(q, k, v, spans, **kwargs):
        adapter.calls.append((q, k, v, spans, kwargs))
        return q + 1

    stub = adapter.library = ModuleType("mindiesd.parallel")
    setattr(stub, "ParallelState", new_state)
    setattr(stub, "distributed_sparse_attention", distributed_attention)
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(module.dist, "get_world_size", lambda group: 2)

    adapter.coordinator = SimpleNamespace(
        ring_world_size=1, allgather_world_size=1, resources=SequenceParallelResources()
    )
    adapter.strategy = SimpleNamespace(
        name="ulysses",
        _ulysses_pg=adapter.group,
        _sp_group=adapter.coordinator,
        _scatter_idx=2,
        _gather_idx=1,
        _ulysses_a2a_permute=False,
    )
    adapter.plan = SimpleNamespace(
        used_len=14, video_spans=None, image_spans=None, prefix_len=6, latent_shape=(2, 2, 2)
    )
    rf = SimpleNamespace(precision="bf16", sparse_type="rf_v3", bsa_backend="eagle", sparsity=0.8, image_sparsity=0.0)
    rf.grouped = False
    rf.parallel = MindIEParallelConfig()
    adapter.impl = SimpleNamespace(rainfusion=rf, softmax_scale=0.125, _resolve_plan=lambda metadata: adapter.plan)
    adapter.attention = Attention.__new__(Attention)
    torch.nn.Module.__init__(adapter.attention)
    vars(adapter.attention).update(
        computation=AttentionComputation.SELF,
        _explicit_cross_contract=False,
        _active_paged_kv_adapter=lambda: None,
        _scheduler_paged_kv=False,
        attn_spec=None,
        causal=False,
        qkv_layout="BSND",
        _has_custom_attention=False,
        is_paged_kv_active=lambda: False,
        effective_attention=lambda: (adapter.impl, SimpleNamespace(get_name=lambda: "RAINFUSION_ATTN"), None),
        paged_kv_cache_role=None,
        _get_active_parallel_strategy=lambda: adapter.strategy,
        _with_kv_cache_dtype=lambda metadata: metadata,
    )
    adapter.query = torch.zeros((1, 8, 4, 8), dtype=torch.bfloat16)
    return adapter


@pytest.mark.parametrize("kv_dtype,expected", [("bf16", torch.bfloat16), ("float", torch.float16)])
def test_fp16_respects_explicit_bf16(adapter, monkeypatch, kv_dtype, expected):
    adapter.impl.rainfusion.precision = "fp16"
    adapter.metadata.extra["kv_cache_dtype"] = kv_dtype
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=lambda q, k, v, **kw: q.clone()))
    monkeypatch.setattr(rainfusion_attn, "_mindiesd_supports_precision", lambda: True)
    q = torch.full((1, 14, 2, 128), 1.003, dtype=torch.float32)
    out = RainFusionAttentionImpl._forward_sparse_npu(adapter.impl, q, q, q, adapter.plan, adapter.metadata)
    assert torch.equal(out, q.to(expected).float())


def run(adapter, *, query=None):
    q = adapter.query if query is None else query
    return module.try_distributed_sparse_attention(adapter.attention, q, q, q, adapter.metadata)


@pytest.mark.parametrize(
    "sparse_type,precision,backend,quantized",
    [
        ("rf_v2", "bf16", "cann", False),
        ("rf_v2", "fp16", "cann", False),
        ("rf_v3", "bf16", "eagle", False),
        ("rf_v3", "fp16", "eagle", False),
        ("rf_v3", "mix", "eagle", False),
        ("rf_v3", "mix", "eagle", True),
        ("rf_v3", "mxfp8", "cann", False),
        ("rf_v3", "mxfp8", "cann", True),
    ],
)
@pytest.mark.parametrize("ulysses", [None, 4, 8])
@pytest.mark.parametrize("enabled", [False, True])
def test_sdk_routes(adapter, sparse_type, precision, backend, quantized, ulysses, enabled):
    rf = adapter.impl.rainfusion
    rf.sparse_type, rf.precision, rf.bsa_backend = sparse_type, precision, backend
    rf.parallel = MindIEParallelConfig(
        overlap_comm=enabled, optimize_attention_pipeline=enabled, quantized_comm=quantized
    )
    if ulysses:
        use_cp(adapter, ulysses)
        adapter.plan.used_len = 251
        adapter.plan.video_spans = [{"start": 123, "latent_shape": [2, 8, 8]}]
    dtype = torch.float16 if precision in ("bf16", "fp16") and enabled else torch.bfloat16
    query = torch.zeros((1, 32, 56, 128), dtype=dtype)
    adapter.metadata.video_layout = VideoTokenLayout(pre_rearranged=bool(ulysses))
    output = adapter.attention(query, query, query, adapter.metadata)
    assert output.dtype == dtype and torch.equal(output, query + 1)
    run(adapter, query=query)
    (state,) = adapter.states
    assert state.group is adapter.group and state.cp_group is getattr(adapter.coordinator, "allgather_group", None)
    assert state.quantized_comm is quantized and state.bsa_backend == backend
    assert state.overlap_comm is enabled and state.optimize_attention_pipeline is enabled
    q, k, v, spans, kwargs = adapter.calls[0]
    if precision in ("bf16", "fp16"):
        expected = torch.float16 if precision == "fp16" else torch.bfloat16
        assert all(t.dtype == expected for t in (q, k, v))
    else:
        assert q is k is v is query
    assert spans == (adapter.plan.video_spans or [{"start": 6, "latent_shape": [2, 2, 2]}])
    assert kwargs == dict(
        used_len=adapter.plan.used_len,
        state=state,
        precision=precision,
        sparse_type=sparse_type,
        pre_rearranged=bool(ulysses),
        scale=0.125,
        sparsity=0.8,
    )


def use_cp(adapter, ulysses_size, cp_size=2):
    adapter.coordinator.allgather_world_size = cp_size
    adapter.coordinator.allgather_group = object()
    adapter.coordinator.ulysses_world_size = ulysses_size
    adapter.coordinator.ulysses_group = adapter.group
    adapter.strategy = SimpleNamespace(
        name="ulysses_allgather_kv", _sp_group=adapter.coordinator, _ulysses=adapter.strategy
    )
    sizes = {None: ulysses_size * cp_size, adapter.coordinator.allgather_group: cp_size, adapter.group: ulysses_size}
    module.dist.get_world_size = lambda group=None: sizes[group]


def test_rf_hoist_skips_strategy_attention(mocker):
    layout = VideoTokenLayout()
    branch = SimpleNamespace(static_kwargs={"video_token_layout": layout})
    block = SimpleNamespace(attn=SimpleNamespace(attention=mocker.Mock(spec=StrategyAttention)))

    assert not helper.maybe_hoist_branch(branch, SimpleNamespace(blocks=[block]))
    assert branch.static_kwargs["video_token_layout"] is layout


@pytest.mark.parametrize("schedule,tail_dense", [({"start_step": 1}, False), ({"dense_steps": [0, 2]}, True)])
def test_rf_hoist_preserves_modalities_and_declines_an_unresolved_plan(adapter, monkeypatch, schedule, tail_dense):
    plan = torch.tensor([0, 1, 4, 5, 2, 3, 10, 11, 12, 13, 6, 7, 8, 9])
    root = ModuleType("mindiesd")
    setattr(
        root, "build_rf_attention_plan", lambda **kwargs: SimpleNamespace(permutation=plan, inverse=torch.argsort(plan))
    )
    monkeypatch.setitem(sys.modules, "mindiesd", root)
    packed = minimax_h3_packed_sequence(
        text_len=4, latent_t=2, latent_h=4, latent_w=4, audio_t=1, include_keyframe_cond=False, seq_len=16
    )
    packed["update_mask"][:2] = False
    packed["audio_update_mask"] = torch.tensor([False, True])
    branch = MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.zeros(4, 2),
        token_tags=torch.arange(16),
        device=torch.device("cpu"),
    )
    branch.img_position_ids_dev = torch.arange(48).reshape(16, 3)
    position_names = ("video_target_pos_dev", "video_cond_pos_dev", "audio_target_pos_dev", "audio_cond_pos_dev")
    positions = [getattr(branch, name).clone() for name in position_names]
    groups = branch.timestep_group_dev.clone()
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=SimpleNamespace(attention=adapter.attention))])
    use_cp(adapter, 4)
    adapter.impl.rainfusion = RainFusionConfig.from_backend_kwargs(
        {"sparsity": 0.8, "sparse_type": "rf_v3", "parallel": {}, **schedule}
    )
    adapter.impl.layer_idx = 0
    adapter.impl._resolve_plan = lambda metadata: RainFusionAttentionImpl._resolve_plan(adapter.impl, metadata)
    adapter.impl._resolve_layout_plan = lambda _: None
    assert not helper.maybe_hoist_branch(branch, model)
    assert not branch.static_kwargs["video_token_layout"].pre_rearranged
    adapter.impl._resolve_layout_plan = lambda _: adapter.plan
    assert helper.maybe_hoist_branch(branch, model)
    layout = branch.static_kwargs["video_token_layout"]
    packed = branch.static_kwargs["packed_seq_params"]
    assert isinstance(layout, VideoTokenLayout) and layout.pre_rearranged
    assert isinstance(packed, dict) and "vsa_prefix_segments" not in packed
    padded = torch.cat((plan, torch.tensor([14, 15])))
    for name, original in zip(position_names, positions, strict=True):
        assert torch.equal(getattr(branch, name), torch.argsort(padded)[original])
    assert torch.equal(branch.timestep_group_dev, groups[padded])
    assert padded.index_select(0, branch.img_pos_dev).tolist() == list(range(6, 14))
    assert padded.index_select(0, branch.audio_pos_dev).tolist() == [4, 5]
    assert padded.index_select(0, branch.text_pos_dev).tolist() == list(range(4))
    assert torch.equal(branch.token_tags_dev, padded)
    assert torch.equal(branch.static_kwargs["img_position_ids"][0], torch.arange(48).reshape(16, 3)[padded])
    adapter.metadata.video_layout = layout
    q = torch.zeros((1, 8, 4, 128), dtype=torch.bfloat16)
    assert run(adapter, query=q) is None
    ctx = SimpleNamespace(denoise_step_idx=0, total_denoise_steps=3)
    monkeypatch.setattr(rainfusion_attn, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(rainfusion_attn, "get_forward_context", lambda: ctx)
    assert run(adapter, query=q) is None
    ctx.denoise_step_idx = 1
    assert torch.equal(run(adapter, query=q), q + 1)
    assert adapter.calls[0][-1]["pre_rearranged"] is True
    ctx.denoise_step_idx = 2
    if tail_dense:
        assert run(adapter, query=q) is None
    else:
        assert torch.equal(run(adapter, query=q), q + 1)
    assert len(adapter.calls) == (1 if tail_dense else 2)


@pytest.mark.parametrize(
    "change",
    [
        lambda a: setattr(a.strategy, "name", "none"),
        lambda a: setattr(a.coordinator, "ring_world_size", 2),
        lambda a: setattr(a.coordinator, "allgather_world_size", 2),
        lambda a: setattr(a.strategy, "_scatter_idx", 1),
        lambda a: setattr(a.strategy, "_ulysses_pg", None),
        lambda a: setattr(module, "get_ulysses_mode", lambda **_: "advanced_uaa"),
        lambda a: setattr(a.attention, "causal", True),
        lambda a: setattr(a.attention, "_has_custom_attention", True),
        lambda a: setattr(a.attention, "is_paged_kv_active", lambda: True),
        lambda a: setattr(a.attention, "paged_kv_cache_role", "read"),
        lambda a: setattr(a.impl, "_resolve_plan", lambda metadata: None),
        lambda a: setattr(a.plan, "used_len", 17),
        lambda a: a.metadata.extra.update(cu_seqlens_q=[0, 7, 14]),
        lambda a: setattr(a.strategy, "_ulysses_a2a_permute", True),
        lambda a: setattr(a.metadata, "attn_mask", a.query),
        lambda a: setattr(a.metadata, "full_attn_spans", ((0, 1),)),
        lambda a: setattr(a.impl.rainfusion, "parallel", None),
        lambda a: setattr(a.metadata, "joint_key", a.query),
        lambda a: a.metadata.extra.update(minimax_h3_reference_kv_post_parallel=(object(), 1, False)),
        lambda a: a.metadata.extra.update(gate_compress=a.query),
        lambda a: a.metadata.extra.update(vdn_window=object()),
        lambda a: a.metadata.extra.update({REFERENCE_ISOLATION: (object(), False)}),
    ],
)
def test_unsupported_calls_decline_before_state_or_collective(adapter, change):
    change(adapter)
    assert run(adapter) is None
    assert not adapter.calls and not adapter.states


def test_teardown_drains_before_releasing_state_and_is_idempotent(adapter, monkeypatch, caplog):
    from contextlib import nullcontext

    run(adapter)
    resource = adapter.coordinator.resources.get_or_create(
        ("mindiesd", adapter.group, None, adapter.query.device, "rf_v3", "bf16", "eagle"), lambda: None
    )
    state, drained = resource.state, []
    caplog.set_level("DEBUG", logger=resource.__class__.__module__)
    monkeypatch.setattr(sys.modules[resource.__class__.__module__].logger, "handlers", [caplog.handler])
    monkeypatch.setattr(module.torch, "npu", SimpleNamespace(device=lambda device: nullcontext()), raising=False)
    monkeypatch.setattr(adapter.platform, "synchronize", lambda: drained.append(resource.state), raising=False)
    adapter.coordinator.resources.close()
    assert drained == [state] and resource.state is None
    assert not {"group", "cp_group"}.intersection(vars(resource))
    assert caplog.records[-1].levelname == "DEBUG" and caplog.records[-1].completed_calls == 1
    adapter.coordinator.resources.close()
    assert drained == [state]
    with pytest.raises(RuntimeError, match="closed"):
        run(adapter)


def test_cp_rejects_disabled_rf_hoisting_at_config_build():
    sparse = {
        "backend": "RAINFUSION_ATTN",
        "block_sparse": {"sparsity": 0.8, "parallel": {"rainfusion_reorder_hoist": False}},
    }
    with pytest.raises(ValueError, match="requires rainfusion_reorder_hoist=true"):
        OmniDiffusionConfig(
            parallel_config={"ulysses_degree": 8, "allgather_degree": 2}, diffusion_attention_config={"default": sparse}
        )


def test_cp_hoisting_check_skips_shared_block_sparse_adapter_specs():
    from vllm_omni.diffusion.data import BlockSparseAttentionSpec

    adapter = BlockSparseAttentionSpec(name="block_sparse")
    config = OmniDiffusionConfig(
        parallel_config={"ulysses_degree": 8, "allgather_degree": 2},
        diffusion_attention_config={"per_role": {"self": adapter}},
    )
    assert config.diffusion_attention_config.per_role["self"] is adapter


@pytest.mark.parametrize("ulysses_size,cp_size", [(2, 2), (4, 3), (4, 8)])
def test_cp_degree_capability_is_owned_by_sdk(adapter, monkeypatch, ulysses_size, cp_size):
    use_cp(adapter, ulysses_size, cp_size)
    config = SimpleNamespace(parallel_config=SimpleNamespace(ulysses_degree=ulysses_size, allgather_degree=cp_size))
    monkeypatch.setattr(rainfusion_attn, "get_current_diffusion_config_or_none", lambda: config)
    RainFusionAttentionImpl._validate_parallel_config(adapter.impl)
    adapter.metadata.video_layout = VideoTokenLayout(pre_rearranged=True)
    q = torch.zeros((1, 32, 56, 128), dtype=torch.bfloat16)
    assert torch.equal(run(adapter, query=q), q + 1)

    def unsupported(*args, **kwargs):
        raise ValueError("SDK topology unsupported")

    monkeypatch.setattr(adapter.library, "distributed_sparse_attention", unsupported)
    with pytest.raises(ValueError, match="SDK topology unsupported"):
        run(adapter, query=q)
    monkeypatch.setattr(adapter.library, "distributed_sparse_attention", lambda *a, **kw: pytest.fail("replayed"))
    with pytest.raises(RuntimeError, match="closed or failed"):
        run(adapter, query=q)


def test_isolated_request_rejects_rf_hoist_before_relabel(adapter):
    branch = SimpleNamespace(static_kwargs={"video_token_layout": SimpleNamespace(pre_rearranged=False)})
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=SimpleNamespace(attention=adapter.attention))])
    model.od_config = SimpleNamespace(kv_isolate=True, kv_offload_config=None)
    with pytest.raises(ValueError, match="isolated request"):
        helper.maybe_hoist_branch(branch, model)
    assert branch.static_kwargs["video_token_layout"].pre_rearranged is False


def test_nonmember_encoder_rank_joins_creation_without_coordinator(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    pipeline = object.__new__(pipeline_module.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._dit_rank = 12
    calls = []
    monkeypatch.setattr(torch.distributed, "new_group", lambda ranks, **kw: calls.append((ranks, kw["backend"])))

    group = pipeline._build_text_encoder_group(8)
    assert calls == [(list(range(8)), pipeline_module.current_omni_platform.dist_backend), (list(range(8)), "gloo")]
    assert group.world_size == 1


def test_image_sparsity_reaches_sdk(adapter):
    adapter.impl.rainfusion.image_sparsity = 0.9
    adapter.plan.image_spans = [{"start": 1, "latent_shape": [2, 2]}]
    run(adapter)
    options = adapter.calls[0][-1]
    assert options["image_spans"] == adapter.plan.image_spans
    assert options["image_sparsity"] == 0.9


def test_reordered_packet_restores_physical_rows(adapter, monkeypatch):
    monkeypatch.setitem(sys.modules, "mindiesd.utils.get_platform", SimpleNamespace(is_a5_device=lambda: True))
    adapter.impl.rainfusion.precision = "mix"
    state = MiniMaxH3ReferenceKVTier2State(
        num_layers=1,
        global_reference_rows=2,
        device=torch.device("cpu"),
        refresh_interval=8,
        packet_io=True,
        packet_resident=True,
    )
    state.set_global_reference_mask(torch.tensor([False, True, False, True]))
    state.begin_step(0)
    adapter.metadata.extra["minimax_h3_reference_kv_post_parallel"] = (state, 0, False)
    adapter.metadata.video_layout = VideoTokenLayout(pre_rearranged=True, rf_permutation=(2, 0, 3, 1))
    adapter.plan.used_len = 4
    run(adapter)
    callback = adapter.calls[0][-1]["post_ulysses_attention"]
    q = torch.arange(4).reshape(1, 4, 1, 1)

    def attend(query, key, value, metadata):
        assert not metadata.video_layout.pre_rearranged
        assert query.flatten().tolist() == [1, 3, 0, 2]
        return query + key + value

    adapter.impl.forward_npu = attend
    assert torch.equal(callback(0, 1, q, q, q), 3 * q)
    state.end_step()
    state.close()


def test_compact_image_spans_bypass_video_only_hybrid(adapter):
    adapter.plan.image_spans = [{"start": 0, "latent_shape": [1, 2]}]
    adapter.impl.qkv_layout = "BSND"
    adapter.impl._can_use_hybrid = lambda *_: True
    adapter.impl._forward_sparse_npu = lambda q, k, v, plan, metadata: q + k
    adapter.metadata.extra.update(minimax_h3_compact_reference_rows=2, max_seqlen_q=4, max_seqlen_k=6)
    adapter.metadata.video_layout = VideoTokenLayout(
        used_len=4, video_spans=(VideoTokenSpan(start=0, latent_grid=(1, 2, 2), role="target"),)
    )
    key = torch.arange(6).reshape(1, 6, 1, 1)
    query = key[:, 2:]
    result = RainFusionAttentionImpl.forward_npu(adapter.impl, query, key, key, adapter.metadata)
    assert torch.equal(result, 2 * query)


def test_reference_image_layout_requires_whole_spans():
    layout = VideoTokenLayout(image_spans=(ImageTokenSpan(1, (1, 2)), ImageTokenSpan(4, (1, 2))))
    compact = VideoTokenLayout(used_len=4)
    mapped = _reference_kv_video_layout(layout, torch.tensor([4, 5]), compact)
    assert mapped.image_spans == (ImageTokenSpan(0, (1, 2)), ImageTokenSpan(3, (1, 2)))
    with pytest.raises(ValueError, match="image span"):
        _reference_kv_video_layout(layout, torch.tensor([4]), compact)


@pytest.mark.parametrize("resident", [False, True])
def test_packet_cache_refresh_and_reuse(resident):
    config = parse_reference_kv_config({"mode": "on", "kv_packet_io": True, "kv_packet_resident": resident})
    state = MiniMaxH3ReferenceKVTier2State.from_config(
        config=config, num_layers=1, global_reference_rows=2, device=torch.device("cpu")
    )
    state.pin_memory = False
    state.set_global_reference_mask(torch.tensor([False, True, False, True]))
    source = torch.arange(16, dtype=torch.float32).reshape(1, 4, 2, 2)
    for step in range(4):
        state.begin_step(step)
        compact = bool(step % 2)
        for packet in range(2):
            full = source[:, :, packet : packet + 1] + (step // 2) * 100
            key = full[:, ::2] if compact else full
            k, v = state.process_post_ulysses_packet(0, packet, 2, key, -key, compact=compact)
            expected = full[:, [1, 3, 0, 2]] if compact else full
            assert torch.equal(k, expected) and torch.equal(v, -expected)
        state.end_step()
    assert state.stats.captured_layers == state.stats.substituted_layers == 2
    assert (state.host_bytes == 0) == resident
    if resident:
        assert state.stats.h2d_steps == state.stats.h2d_bytes == 0
    order, kv_order, inverse = state.attention_row_orders((3, 0, 1, 2), True, padding=1)
    assert order.tolist() == [1, 0, 2] and kv_order.tolist() == [0, 1, 3, 2, 4]
    assert order[inverse].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="padding must be non-negative"):
        state.attention_row_orders((3, 0, 1, 2), True, padding=-1)
    with pytest.raises(ValueError, match="permutation"):
        state.attention_row_orders((0, 1, 2, 3), True, padding=1)
    state.close()
    assert state._resident_pool is None and not state._attention_row_orders


@pytest.mark.parametrize("options", [{}, {"kv_packet_io": True, "kv_host_quantization": "int8"}])
def test_resident_packet_cache_requires_unquantized_packets(options):
    with pytest.raises(ValueError, match="kv_packet_resident"):
        parse_reference_kv_config({"mode": "on", "kv_packet_resident": True, **options})
