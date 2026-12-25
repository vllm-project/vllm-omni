# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 packed attention: Ascend operator parity and fallback selection."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2 import attention
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler
from vllm_omni.diffusion.models.magi2.layers.native.attention_ops import torch_varlen_attention_with_sink
from vllm_omni.diffusion.models.magi2.layers.npu import attention_ops as npu_attention
from vllm_omni.diffusion.models.magi2.preview_data_proxy import (
    Magi2DataProxy,
    Magi2PreviewDataProxyConfig,
    ModelInput,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.fixture
def npu_runtime():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an available NPU")
    return torch_npu


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
def test_npu_data_proxy_keeps_varlen_bounds_on_cpu(npu_runtime):
    proxy = Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=0))
    packed = proxy.process_input(
        ModelInput(
            x_t=torch.zeros(1, 2, 1, 1, 2, device="npu"),
            audio_x_t=torch.zeros(1, 1, 2, device="npu"),
            audio_feat_len=[1],
            txt_feat=torch.zeros(1, 1, 2, device="npu"),
            txt_feat_len=[1],
            t=torch.tensor([0.5], device="npu"),
        )
    )

    bounds = packed.varlen_handler.cu_seqlens_q
    assert bounds is packed.varlen_handler.cu_seqlens_k
    assert bounds is not None
    assert bounds.device.type == "cpu"
    assert bounds.dtype == torch.int32
    assert packed.token_sequence.device.type == "npu"
    assert packed.token_sequence.shape[0] == 4
    assert bounds.tolist() == [0, 4]


def _inputs(head_dim=64, kv_heads=2, sink_count=2, *, cu_q=(0, 3, 9), cu_k=(0, 4, 11)):
    generator = torch.Generator().manual_seed(19)
    q = torch.randn(cu_q[-1], 4, head_dim, generator=generator).to(torch.bfloat16)
    k = torch.randn(cu_k[-1], kv_heads, head_dim, generator=generator).to(torch.bfloat16)
    v = torch.randn(cu_k[-1], kv_heads, head_dim, generator=generator).to(torch.bfloat16)
    sink = None
    if sink_count is not None:
        sink = torch.linspace(-1.98765, 2.12345, sink_count * 4).reshape(sink_count, 4)
    bounds_q = torch.tensor(cu_q, dtype=torch.int64)
    bounds_k = torch.tensor(cu_k, dtype=torch.int64)
    varlen = VarlenHandler(bounds_q, bounds_k, torch.diff(bounds_q).max().item(), torch.diff(bounds_k).max().item())
    return q, k, v, sink, varlen


@pytest.mark.cpu
@pytest.mark.parametrize("softcap", [-1.0, 2.0])
def test_npu_attention_cpu_inputs_use_native(mocker, softcap):
    q, k, v, sink, varlen = _inputs()
    expected = torch_varlen_attention_with_sink(
        q, k, v, cu_seqlens_q=varlen.cu_seqlens_q, cu_seqlens_k=varlen.cu_seqlens_k, sink=sink, softcap=softcap
    )
    fallback = mocker.spy(npu_attention, "native_varlen_attention_with_sink")

    actual = npu_attention.varlen_attention_with_sink(
        q,
        k,
        v,
        cu_seqlens_q=varlen.cu_seqlens_q,
        cu_seqlens_k=varlen.cu_seqlens_k,
        max_seqlen_q=varlen.max_seqlen_q,
        max_seqlen_k=varlen.max_seqlen_k,
        sink=sink,
        softcap=softcap,
    )

    fallback.assert_called_once()
    assert fallback.call_args.kwargs["softcap"] == softcap
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize(
    "head_dim,kv_heads,sink_count,noncontiguous,bounds_device",
    [
        pytest.param(64, 4, None, False, "cpu", id="mha-no-sink"),
        pytest.param(128, 2, 1, False, "npu", id="gqa-one-sink-device-bounds"),
        pytest.param(128, 2, 2, True, "cpu", id="gqa-multiple-sinks-strided"),
        pytest.param(64, 2, 0, False, "cpu", id="gqa-empty-sink"),
    ],
)
def test_real_npu_attention_matches_sink_oracle(
    mocker, npu_runtime, head_dim, kv_heads, sink_count, noncontiguous, bounds_device
):
    q, k, v, sink, varlen = _inputs(head_dim, kv_heads, sink_count)
    expected = torch_varlen_attention_with_sink(
        q, k, v, cu_seqlens_q=varlen.cu_seqlens_q, cu_seqlens_k=varlen.cu_seqlens_k, sink=sink
    )
    device_inputs = tuple(tensor.to("npu") for tensor in (q, k, v))
    if noncontiguous:
        device_inputs = tuple(tensor.transpose(0, 1).contiguous().transpose(0, 1) for tensor in device_inputs)
        assert all(not tensor.is_contiguous() for tensor in device_inputs)
    device_sink = None if sink is None else sink.to("npu")
    device_varlen = VarlenHandler(
        varlen.cu_seqlens_q.to(bounds_device),
        varlen.cu_seqlens_k.to(bounds_device),
        varlen.max_seqlen_q,
        varlen.max_seqlen_k,
    )
    provider = mocker.spy(npu_runtime, "npu_fused_infer_attention_score_v2")
    fallback = mocker.spy(npu_attention, "native_varlen_attention_with_sink")
    assert attention.varlen_attention_with_sink is npu_attention.varlen_attention_with_sink

    with torch.inference_mode():
        actual = attention.packed_attention_with_sink(*device_inputs, device_varlen, sink=device_sink)

    provider.assert_called_once()
    fallback.assert_not_called()
    args, kwargs = provider.call_args
    assert all(tensor.is_contiguous() for tensor in args[:3])
    assert kwargs["actual_seq_qlen"] == [3, 9]
    assert kwargs["actual_seq_kvlen"] == [4, 11]
    assert kwargs["num_query_heads"] == 4 and kwargs["num_key_value_heads"] == kv_heads
    assert kwargs["softmax_scale"] == head_dim**-0.5
    assert kwargs["input_layout"] == "TND" and kwargs["sparse_mode"] == 0
    assert kwargs["return_softmax_lse"] is False
    if sink_count:
        folded = kwargs["learnable_sink"]
        assert folded.dtype == torch.bfloat16 and folded.device.type == "npu" and folded.is_contiguous()
        torch.testing.assert_close(folded.cpu(), torch.logsumexp(sink, dim=0).to(torch.bfloat16), rtol=0, atol=0)
    else:
        assert kwargs["learnable_sink"] is None
    assert actual.shape == q.shape and actual.dtype == q.dtype and actual.device.type == "npu"
    assert torch.isfinite(actual).all()
    # Check the FP32 oracle, including the adapter's extra BF16 sink-logit rounding.
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=3e-3)
    for device_tensor, original in zip(device_inputs, (q, k, v), strict=True):
        torch.testing.assert_close(device_tensor.cpu(), original, rtol=0, atol=0)
    if sink is not None:
        assert device_sink is not None
        torch.testing.assert_close(device_sink.cpu(), sink, rtol=0, atol=0)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
def test_real_npu_attention_matches_sink_oracle_across_tiles(mocker, npu_runtime):
    q, k, v, sink, varlen = _inputs(128, 2, 2, cu_q=(0, 37, 300), cu_k=(0, 41, 330))
    expected = torch_varlen_attention_with_sink(
        q, k, v, cu_seqlens_q=varlen.cu_seqlens_q, cu_seqlens_k=varlen.cu_seqlens_k, sink=sink
    )
    provider = mocker.spy(npu_runtime, "npu_fused_infer_attention_score_v2")
    fallback = mocker.spy(npu_attention, "native_varlen_attention_with_sink")

    with torch.inference_mode():
        actual = attention.packed_attention_with_sink(
            q.to("npu"), k.to("npu"), v.to("npu"), varlen, sink=sink.to("npu")
        )

    provider.assert_called_once()
    fallback.assert_not_called()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=3e-3)


@pytest.mark.cpu
def test_full_mask_excludes_padded_blocks():
    from vllm_omni.diffusion.models.magi2.layers.npu.bsa import _full_mask

    mask = _full_mask(torch.device("cpu"), 3, (128, 129), (257, 128))
    expected = torch.tensor([[[1, 1, 1], [0, 0, 0]], [[1, 0, 0], [1, 0, 0]]], dtype=torch.int8)
    torch.testing.assert_close(mask, expected[:, None].expand(-1, 3, -1, -1))


@pytest.mark.cpu
def test_full_mask_reuses_usp4_head_widths():
    from vllm_omni.diffusion.models.magi2.layers.npu.bsa import _full_mask

    device = torch.device("cpu")
    lengths = (128, 129)
    masks = {h: _full_mask(device, h, lengths, lengths) for h in range(1, 7)}
    for h in (6, 3, 3, 1, 5, 1, 4, 1, 2, 2, 2):
        assert _full_mask(device, h, lengths, lengths) is masks[h]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "chunks,sizes,expected",
    [(0, None, None), (2, None, (3, 3)), (3, [1, 4, 1], (1, 4, 1)), (2, [1, 5], (1, 5)), (2, [1, 3], None)],
)
def test_bsa_overlap_shares_one_runner(monkeypatch, chunks, sizes, expected):
    from vllm_omni.diffusion.attention.parallel import factory
    from vllm_omni.diffusion.models.magi2.layers.npu.bsa_overlap import configure_bsa_overlap

    monkeypatch.setattr(factory, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    parallel = SimpleNamespace(
        ulysses_overlap_chunks=chunks,
        ulysses_degree=4,
        tensor_parallel_size=1,
        ulysses_a2a_backend="auto",
        use_hsdp=False,
    )
    config = SimpleNamespace(parallel_config=parallel, additional_config={"ulysses_overlap_chunk_sizes": sizes})
    model = torch.nn.ModuleList([attention.Magi2PackedAttentionKernel(-1.0) for _ in range(2)])
    configure_bsa_overlap(model, config)
    runner = model[0].overlap
    assert runner is model[1].overlap
    assert (runner.widths if runner else None) == expected

    config.additional_config["ulysses_overlap_chunk_sizes"] = [0, 6]
    with pytest.raises(ValueError, match="positive|Set ulysses_overlap_chunks"):
        configure_bsa_overlap(model, config)


@pytest.mark.cpu
def test_bsa_overlap_honors_peer_mismatch(mocker):
    from vllm_omni.diffusion.models.magi2.layers.npu.bsa_overlap import BSAOverlap
    from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

    runner = BSAOverlap((1, 4, 1))
    q = torch.zeros(2, 24, 128, dtype=torch.bfloat16)
    sink = torch.zeros(1, 24)
    group = Magi2ParallelGroup(None, 4, 0)
    args = (q, q, q, VarlenHandler(None, None), [2, 2, 2, 1], sink, group)
    run = mocker.patch.object(runner, "_run", return_value=q)
    mocker.patch.object(attention, "ulysses_packed_attention_with_sink", return_value=q)
    vote = mocker.patch.object(torch.distributed, "all_reduce", side_effect=lambda same, **kwargs: same.zero_())

    assert runner._checked_attention(*args) is q
    assert runner.exact is False
    assert runner._checked_attention(*args) is None
    assert not runner.parts
    run.assert_called_once()
    vote.assert_called_once_with(mocker.ANY, op=torch.distributed.ReduceOp.MIN, group=group.group)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("heads,kv_heads,width,sinks", [(6, 6, 128, 2), (3, 3, 64, 1), (4, 2, 128, 2), (4, 4, 128, 0)])
def test_full_bsa_packed_attention(monkeypatch, mocker, npu_runtime, heads, kv_heads, width, sinks):
    pytest.importorskip("mindiesd.layers._custom_ops")
    monkeypatch.setenv("MAGI2_NPU_BSA", "1")
    cu_q, cu_k = torch.tensor([0, 37, 300]), torch.tensor([0, 41, 330])
    generator = torch.Generator().manual_seed(19)
    q = torch.randn(300, heads, width, generator=generator).bfloat16()
    k, v = (torch.randn(330, kv_heads, width, generator=generator).bfloat16() for _ in range(2))
    sink = torch.linspace(0.0, 8.0, sinks * heads).reshape(sinks, heads) if sinks else None
    expected = torch_varlen_attention_with_sink(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, sink=sink)
    provider = mocker.spy(torch.ops.mindiesd, "block_sparse_attention")
    with torch.inference_mode():
        actual = npu_attention.varlen_attention_with_sink(
            q.to("npu"),
            k.to("npu"),
            v.to("npu"),
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            sink=sink.to("npu") if sink is not None else None,
        )
    provider.assert_called_once()
    kwargs = provider.call_args.kwargs
    assert kwargs["softmax_lse_flag"] == int(sink is not None)
    assert kwargs["actual_seq_lengths"] == (37, 263)
    assert kwargs["actual_seq_lengths_kv"] == (41, 289)
    assert actual.shape == q.shape and actual.dtype == q.dtype and actual.device.type == "npu"
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=3e-3)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
def test_npu_attention_positive_softcap_uses_native(mocker, npu_runtime, monkeypatch):
    monkeypatch.setenv("MAGI2_NPU_BSA", "1")
    q, k, v, sink, varlen = _inputs()
    expected = torch_varlen_attention_with_sink(
        q,
        k,
        v,
        cu_seqlens_q=varlen.cu_seqlens_q,
        cu_seqlens_k=varlen.cu_seqlens_k,
        sink=sink,
        softcap=2.0,
    )
    device_varlen = VarlenHandler(
        varlen.cu_seqlens_q.to("npu"), varlen.cu_seqlens_k.to("npu"), varlen.max_seqlen_q, varlen.max_seqlen_k
    )
    provider = mocker.spy(npu_runtime, "npu_fused_infer_attention_score_v2")
    fallback = mocker.spy(npu_attention, "native_varlen_attention_with_sink")

    with torch.inference_mode():
        actual = attention.packed_attention_with_sink(
            q.to("npu"), k.to("npu"), v.to("npu"), device_varlen, sink=sink.to("npu"), softcap=2.0
        )

    provider.assert_not_called()
    fallback.assert_called_once()
    assert fallback.call_args.kwargs["softcap"] == 2.0
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=3e-3)
