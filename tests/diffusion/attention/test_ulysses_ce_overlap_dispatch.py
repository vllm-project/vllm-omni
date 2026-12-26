# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention import layer
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flashinfer_attn import FlashInferAttentionBackend
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
from vllm_omni.diffusion.attention.backends.trtllm_attn import QuantConfig, TrtllmAttentionBackend
from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _CudaTensor:
    """A CPU tensor that reports ``is_cuda`` so eligibility can be checked without a GPU."""

    is_cuda = True

    def __init__(self, tensor):
        self._tensor = tensor

    def __getattr__(self, name):
        return getattr(self._tensor, name)


@pytest.fixture(autouse=True)
def _nvidia_cuda(monkeypatch):
    monkeypatch.setattr(layer, "_is_nvidia_cuda", lambda: True)


def _case(**overrides):
    attention = SimpleNamespace(use_ring=False, _explicit_cross_contract=False, _has_custom_attention=False)
    strategy = SimpleNamespace(
        name="ulysses",
        ce_overlap_chunks=2,
        _ulysses_a2a_permute=True,
        _scatter_idx=2,
        _gather_idx=1,
        _sp_group=SimpleNamespace(ring_world_size=1, ulysses_world_size=2),
    )
    tensor = torch.empty(1, 8, 8, 16)
    args: dict[str, object] = dict(query=_CudaTensor(tensor), key=_CudaTensor(tensor), value=_CudaTensor(tensor))
    args["attn_metadata"] = AttentionMetadata()
    args["use_paged_attention"] = False
    for name, value in overrides.items():
        target = attention if hasattr(attention, name) else strategy if hasattr(strategy, name) else None
        if target is None:
            args[name] = value
        else:
            setattr(target, name, value)
    return attention, strategy, args


@pytest.mark.parametrize(
    "overrides",
    [
        {"ce_overlap_chunks": 0},
        {"name": "ring"},
        {"use_ring": True},
        {"_explicit_cross_contract": True},
        {"_has_custom_attention": True},
        {"_ulysses_a2a_permute": False},
        {"_scatter_idx": 1},
        {"_sp_group": SimpleNamespace(ring_world_size=2, ulysses_world_size=2)},
        {"_sp_group": SimpleNamespace(ring_world_size=1, ulysses_world_size=1)},
        {"use_paged_attention": True},
        {"query": torch.empty(1, 8, 8, 16)},
        {"key": _CudaTensor(torch.empty(1, 8, 4, 16))},
        {"value": _CudaTensor(torch.empty(1, 8, 16, 16)[:, :, ::2])},
        {"query": _CudaTensor(torch.empty(1, 8, 6, 16))},
        {"attn_metadata": AttentionMetadata(attn_mask=torch.ones(1, 8, dtype=torch.bool))},
        {"attn_metadata": AttentionMetadata(joint_query=torch.empty(1, 2, 8, 16))},
        {"attn_metadata": AttentionMetadata(extra={"gate_compress": torch.empty(1)})},
        {"attn_metadata": AttentionMetadata(extra={REFERENCE_ISOLATION: (None, None)})},
    ],
)
def test_ineligible_layers_keep_the_standard_path(monkeypatch, overrides):
    monkeypatch.setattr(layer, "get_ulysses_mode", lambda default: "strict")
    attention, strategy, args = _case(**overrides)
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


def test_non_strict_mode_keeps_the_standard_path(monkeypatch):
    monkeypatch.setattr(layer, "get_ulysses_mode", lambda default: "advanced_uaa")
    attention, strategy, args = _case()
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


@pytest.mark.parametrize("platform_is_cuda, hip", [(False, None), (True, "6.4")])
def test_rocm_keeps_the_standard_path(monkeypatch, platform_is_cuda, hip):
    """ROCm tensors report ``is_cuda``; the copy-engine overlap must not load the NVIDIA driver there."""
    monkeypatch.undo()
    monkeypatch.setattr(layer, "get_ulysses_mode", lambda default: "strict")
    monkeypatch.setattr(layer.current_omni_platform, "is_cuda", lambda: platform_is_cuda)
    monkeypatch.setattr(layer.torch.version, "hip", hip)
    attention, strategy, args = _case()
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


def _decode_case(dtype=torch.bfloat16, *, kv_seq=8, kv_heads=8, prefix=5):
    q = torch.empty(1, 8, 8, 16, dtype=dtype)
    kv = torch.empty(1, kv_seq, kv_heads, 16, dtype=dtype)
    metadata = AttentionMetadata()
    if prefix:
        cache = torch.empty(1, prefix, kv_heads, 16, dtype=dtype)
        metadata = AttentionMetadata(joint_query=q[:, :0], joint_key=cache, joint_value=cache)
    attention, strategy, args = _case(
        query=_CudaTensor(q), key=_CudaTensor(kv), value=_CudaTensor(kv), attn_metadata=metadata
    )
    attention.causal = False
    attention._schedule_configured = False
    attention.attn_backend = SDPABackend
    attention.attention = _Impl()
    attention.effective_attention = lambda: layer.Attention.effective_attention(attention)
    attention._effective_kv_cache_dtype = lambda: None
    return attention, strategy, args


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kv_seq,kv_heads,prefix", [(11, 8, 0), (8, 8, 16), (8, 8, 4124), (5, 4, 3), (8, 4, 0)])
def test_decode_overlap_eligibility(dtype, kv_seq, kv_heads, prefix):
    attention, strategy, args = _decode_case(dtype, kv_seq=kv_seq, kv_heads=kv_heads, prefix=prefix)
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"joint_query": None},
        {"joint_query": torch.empty(1, 0, 4, 16, dtype=torch.bfloat16)},
        {"joint_valid_len": 3},
        {"ulysses_suffix_padding": 1},
        {"joint_query": torch.empty(1, 5, 8, 16, dtype=torch.bfloat16)},
        {"joint_value": None},
        {"joint_key": torch.empty(1, 5, 4, 16, dtype=torch.bfloat16)},
        {"joint_value": torch.empty(1, 5, 8, 16, dtype=torch.float16)},
        {"joint_strategy": "rear"},
        {"joint_sharded": True},
        {"joint_attn_mask": torch.ones(1, 5, dtype=torch.bool)},
        {"attn_mask": torch.ones(1, 21, dtype=torch.bool)},
        {"full_attn_spans": [[(0, 5)]]},
        {"extra": {"ulysses_sp_padding": 1}},
        {"extra": {"valid_kv_length": 19}},
    ],
)
def test_unsupported_joint_layout_keeps_standard_exchange(change):
    attention, strategy, args = _decode_case()
    args["attn_metadata"] = replace(args["attn_metadata"], **change)
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


@pytest.mark.parametrize(
    "kv",
    [
        torch.empty(1, 0, 8, 16, dtype=torch.bfloat16),
        torch.empty(2, 8, 8, 16, dtype=torch.bfloat16),
        torch.empty(1, 8, 8, 32, dtype=torch.bfloat16),
        torch.empty(1, 1, 8, 16, dtype=torch.bfloat16).expand(1, 11, 8, 16),
    ],
)
def test_invalid_kv_shards_keep_standard_exchange(kv):
    attention, strategy, args = _decode_case(prefix=0)
    args["key"] = args["value"] = _CudaTensor(kv)
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


def test_causal_decode_keeps_standard_exchange():
    attention, strategy, args = _decode_case()
    attention.causal = True
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


@pytest.mark.parametrize("kv_heads", [2, 12])
def test_unaligned_kv_heads_keep_standard_exchange(kv_heads):
    attention, strategy, args = _decode_case(kv_heads=kv_heads, prefix=0)
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


@pytest.mark.parametrize("prefix", [0, 5])
def test_decode_overlap_honors_effective_quantization(prefix):
    attention, strategy, args = _decode_case(kv_seq=11, prefix=prefix)
    args["attn_metadata"].extra["kv_cache_dtype"] = "fp8"
    attention._effective_kv_cache_dtype = lambda: "fp8"
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0
    attention._effective_kv_cache_dtype = lambda: "float"
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 2


@pytest.mark.parametrize("prefix", [0, 5])
@pytest.mark.parametrize(
    "backend,dense,quantized",
    [
        (
            FlashInferAttentionBackend,
            SimpleNamespace(dtype_vo=torch.bfloat16),
            SimpleNamespace(dtype_vo=torch.float8_e4m3fn),
        ),
        (
            TrtllmAttentionBackend,
            SimpleNamespace(quant=QuantConfig()),
            SimpleNamespace(quant=QuantConfig(dtype_qk="int8")),
        ),
    ],
)
def test_backend_quantization_follows_active_profile(monkeypatch, prefix, backend, dense, quantized):
    attention, strategy, args = _decode_case(kv_seq=11, prefix=prefix)
    attention._schedule_configured = True
    attention.attn_backend = backend
    attention.attention = quantized
    attention._schedule_candidates = {
        "dense": layer.ScheduleCandidate(backend, None, dense, True),
        "low_precision": layer.ScheduleCandidate(backend, None, quantized, True),
    }
    for profile, chunks in [(None, 0), ("dense", 2), ("low_precision", 0)]:
        monkeypatch.setattr(layer, "get_attention_schedule_profile", lambda name=profile: name)
        assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == chunks


def test_undeclared_backend_keeps_standard_exchange():
    attention, strategy, args = _decode_case()
    attention.attn_backend = None
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


def test_eligible_layer_runs_local_attention_per_chunk(monkeypatch):
    monkeypatch.setattr(layer, "get_ulysses_mode", lambda default: "strict")
    attention, strategy, args = _case()
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 2

    metadata = AttentionMetadata()
    calls = []
    attention._with_kv_cache_dtype = lambda m: m

    def local_attention(q, k, v, metadata):
        calls.append(metadata)
        return q

    attention._run_local_attention = local_attention

    def runner(pg, query, key, value, attn_fn, *, chunks, chunk_sizes, prefix_kv):
        assert prefix_kv is None
        assert chunk_sizes is None
        assert pg == "pg" and chunks == 2
        return attn_fn(query, key, value)

    monkeypatch.setattr(ulysses_ce_overlap, "run_ulysses_ce_overlap", runner)
    strategy._ulysses_pg = "pg"
    query = torch.randn(1, 8, 8, 16)
    output = layer.Attention._forward_ulysses_ce_overlap(attention, strategy, query, query, query, metadata, 2)
    # The runner's output buffer is reused by the next call, so model code gets a copy.
    assert torch.equal(output, query) and output is not query and calls == [metadata]


def test_no_overlap_while_capturing_a_cuda_graph(monkeypatch):
    attention, strategy, args = _case()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert layer.Attention._ulysses_ce_overlap_chunks(attention, strategy, **args) == 0


class _Impl:
    flashinfer_backend = "fa2"


def _verifying_layer(monkeypatch, *, match=True, fail=None, seq_len=8):
    """A layer whose overlap and standard paths are fakes; records which ran and every all_reduce."""
    from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap

    monkeypatch.setattr(ulysses_ce_overlap, "VERDICTS", {})
    calls = []
    monkeypatch.setattr(layer.torch.distributed, "all_reduce", lambda t, op, group: calls.append("all_reduce"))
    reference = torch.randn(1, seq_len, 8, 16)
    attention = SimpleNamespace(impl=_Impl())
    strategy = SimpleNamespace(_ulysses_pg=SimpleNamespace(group_name="pg"))
    attention._with_kv_cache_dtype = lambda m: m

    def probe(pg, device, fn):
        calls.append("probe")
        return True

    monkeypatch.setattr(ulysses_ce_overlap, "verify_ulysses_ce_kernel", probe, raising=False)
    attention.strategy = strategy

    def call():
        query = torch.empty_like(reference)
        return layer.Attention._ulysses_ce_overlap_or_none(attention, strategy, query, query, query, None, 2)

    def overlap(strategy, q, k, v, m, chunks):
        calls.append("overlap")
        if fail == "overlap":
            raise RuntimeError("overlap failed")
        return reference.clone() if match else reference + 1

    def standard(q, k, v, m):
        # The reference run re-enters the dispatch; the pending verdict sends it down the standard exchange.
        if layer.Attention._ulysses_ce_overlap_or_none(attention, strategy, q, k, v, m, 2) is not None:
            raise AssertionError("the reference run must take the standard exchange")
        calls.append("standard")
        if fail == "standard":
            raise RuntimeError("standard failed")
        return reference

    attention._forward_ulysses_ce_overlap = overlap
    attention._forward_impl = standard
    attention.effective_attention = lambda: (attention.impl, None, None)
    return attention, call, calls, reference, ulysses_ce_overlap.VERDICTS


@pytest.mark.parametrize("match", [True, False])
def test_overlap_is_verified_once_then_reused(monkeypatch, match):
    """The first call at a shape runs both paths; later calls follow the cached verdict without verifying again."""
    _, call, calls, reference, _ = _verifying_layer(monkeypatch, match=match)
    assert call() is reference
    assert calls == ["overlap", "standard", "all_reduce"]
    calls.clear()
    second = call()
    if match:
        assert second is not None and calls == ["overlap"]
    else:
        assert second is None and calls == []


def test_verdict_distinguishes_local_kv_and_replicated_prefix(monkeypatch):
    attention, _, calls, _, verdicts = _verifying_layer(monkeypatch)
    q = torch.empty(1, 8, 8, 16)
    for kv_len, prefix_len in [(8, 0), (8, 4), (10, 0), (8, 6), (8, 4)]:
        kv = torch.empty(1, kv_len, 8, 16)
        metadata = None
        if prefix_len:
            prefix = torch.empty(1, prefix_len, 8, 16)
            metadata = AttentionMetadata(joint_query=q[:, :0], joint_key=prefix, joint_value=prefix)
        layer.Attention._ulysses_ce_overlap_or_none(attention, attention.strategy, q, kv, kv, metadata, 2)
    assert len(verdicts) == calls.count("all_reduce") == 4


@pytest.mark.parametrize("seq_len,prefix", [(8, 0), (8, 4), (1, 4)])
@pytest.mark.parametrize("saturated", [False, True], ids=["constant", "alternating"])
def test_unrepresentative_warmup_cannot_certify_head_chunking(monkeypatch, seq_len, prefix, saturated):
    attention, _, calls, reference, verdicts = _verifying_layer(monkeypatch, seq_len=seq_len)
    query = torch.zeros_like(reference)
    key = torch.zeros(1, 4, 4, 16)
    metadata = None
    if prefix:
        cached = torch.zeros(1, prefix, 4, 16)
        metadata = AttentionMetadata(joint_query=query[:, :0], joint_key=cached, joint_value=cached)
    reference.fill_(1)
    if saturated:
        reference[:, 1::2] = -1
        reference[:, :, 1::2] *= -1

    def run():
        return layer.Attention._ulysses_ce_overlap_or_none(attention, attention.strategy, query, key, key, metadata, 2)

    monkeypatch.setattr(ulysses_ce_overlap, "verify_ulysses_ce_kernel", lambda pg, device, fn: False)
    assert run() is reference
    assert list(verdicts.values()) == [False]
    assert run() is None
    assert calls == ["overlap", "standard", "all_reduce"]


def test_probe_mismatch_on_another_rank_disables_overlap(monkeypatch):
    attention, _, calls, reference, verdicts = _verifying_layer(monkeypatch)

    def peer_rejects(vote, op, group):
        assert vote.item() == 1 and op == torch.distributed.ReduceOp.MIN and group == attention.strategy._ulysses_pg
        vote.zero_()
        calls.append("peer_rejects")

    monkeypatch.setattr(layer.torch.distributed, "all_reduce", peer_rejects)
    k = reference[:, :4]
    args = (attention, attention.strategy, reference, k, k, None, 2)
    assert layer.Attention._ulysses_ce_overlap_or_none(*args) is reference
    assert layer.Attention._ulysses_ce_overlap_or_none(*args) is None
    assert list(verdicts.values()) == [False]
    assert calls == ["overlap", "standard", "probe", "peer_rejects"]


def test_chunk_probe_runs_once_per_scale(monkeypatch):
    attention, _, calls, reference, verdicts = _verifying_layer(monkeypatch)
    k = reference[:, :4]
    for scale in (0.25, 0.25, 0.125):
        attention.impl.softmax_scale = scale
        layer.Attention._ulysses_ce_overlap_or_none(attention, attention.strategy, reference, k, k, None, 2)
    assert list(verdicts.values()) == [True, True]
    assert calls.count("overlap") == 3 and calls.count("probe") == calls.count("all_reduce") == 2


def test_verdict_is_keyed_by_ordered_chunk_sizes(monkeypatch):
    attention, call, calls, _, verdicts = _verifying_layer(monkeypatch)
    for chunk_sizes in [(1, 3), (3, 1), (1, 3), None]:
        attention.strategy.ce_overlap_chunk_sizes = chunk_sizes
        call()
    assert len(verdicts) == calls.count("all_reduce") == 3


def test_verdict_is_keyed_by_attention_kernel(monkeypatch):
    """A scheduled switch to another kernel at the same shape is verified on its own."""
    attention, call, calls, _, _ = _verifying_layer(monkeypatch)
    call()
    attention.impl = SimpleNamespace(flashinfer_backend="cute-dsl")
    calls.clear()
    call()
    assert calls == ["overlap", "standard", "all_reduce"]


@pytest.mark.parametrize("fail", ["overlap", "standard"])
def test_failed_verification_leaves_no_verdict(monkeypatch, fail):
    """A failure on one rank must not leave a verdict that sends it down a different path than its peers later."""
    _, call, _, _, verdicts = _verifying_layer(monkeypatch, fail=fail)
    with pytest.raises(RuntimeError):
        call()
    assert verdicts == {}
