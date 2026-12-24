# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
import weakref
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.npu import ulysses_laser as laser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.parallel]


@pytest.fixture
def npu(monkeypatch):
    device = SimpleNamespace(is_current_stream_capturing=lambda: False, current_stream=lambda: 1)
    monkeypatch.setattr(torch, "npu", device, raising=False)
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    return device


def test_uses_only_the_pinned_laser_wrapper(monkeypatch):
    class Laser:
        @classmethod
        def forward_attn_bnsd(cls, params, query, key, value, mask=None, scale=None):
            return params

    def resolve(params, op, layout):
        assert op == "ascend_laser_attention" and layout == "BNSD"
        return partial(Laser.forward_attn_bnsd, params)

    dispatch = SimpleNamespace(get_attention_function=resolve, get_manual_attention_op_type=lambda params, op: op)
    modules = {
        "layers.flash_attn.ascend_laser_attention": SimpleNamespace(AscendLaserAttention=Laser),
        "layers.flash_attn.attention_forward": dispatch,
        "layers.flash_attn.common": SimpleNamespace(AttentionParam=SimpleNamespace),
        "utils.exception": SimpleNamespace(ParametersInvalid=ValueError),
        "utils.get_platform": SimpleNamespace(NPUDevice=SimpleNamespace(A2=2, A3=3), get_npu_device=lambda: 2),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, "mindiesd." + name, module)
    monkeypatch.setattr(laser, "version", lambda name: "3.3.5")
    assert laser._resolve_laser(37760, 37736) is None
    monkeypatch.setattr(laser, "version", lambda name: "3.3.4")
    kernel = laser._resolve_laser(37760, 37736)
    params = kernel(None, None, None)
    assert params.head_first and params.dtype == torch.bfloat16
    assert (params.head_num, params.head_dim, params.q_seqlen, params.kv_seqlen) == (14, 128, 37760, 37736)
    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "get_manual_attention_op_type", lambda params, op: "fused_attn_score")
        assert laser._resolve_laser(37760, 37736) is None
    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "get_attention_function", lambda *args: partial(resolve(*args), mask=object()))
        assert laser._resolve_laser(37760, 37736) is None
    monkeypatch.setattr(Laser, "forward_attn_bnsd", lambda params, query, value, key, mask=None, scale=None: None)
    assert laser._resolve_laser(37760, 37736) is None


def test_only_standard_dense_h3_ulysses_is_eligible(monkeypatch, tmp_path):
    from vllm_omni.diffusion.attention import layer as attention_layer
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
    from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention

    group = object()
    sp = SimpleNamespace(ulysses_group=group, ulysses_world_size=4, ring_world_size=1, allgather_world_size=1)
    strategy = UlyssesParallelAttention(sp, 2, 1, use_sync=False, strict_pure=True)
    monkeypatch.setattr(strategy, "_packed_qkv", False)
    monkeypatch.setattr(attention_layer, "get_attn_backend_for_role", lambda **kw: (FlashAttentionBackend, None))
    monkeypatch.setattr(attention_layer, "build_parallel_attention_strategy", lambda **kw: strategy)
    attention = attention_layer.Attention(
        num_heads=56, head_size=128, softmax_scale=128**-0.5, causal=False, qkv_layout="BSND", role="minimax_h3.dit"
    )
    layer = SimpleNamespace(
        num_heads=56,
        num_kv_heads=56,
        head_dim=128,
        attention=attention,
        enrc_partitions=1,
        to_gate_compress=None,
        vdn=None,
    )
    blocks = [SimpleNamespace(attn=layer)]
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(ulysses_degree=4),
    )
    assert laser.LaserRequest.supports(config, blocks)
    assert laser._supports_layer(layer, group)
    for target, key, value in (
        (strategy, "_packed_qkv", True),
        (strategy, "ce_overlap_chunks", 2),
        (strategy, "_ulysses_a2a_permute", True),
        (layer, "enrc_partitions", 4),
        (layer, "num_kv_heads", 28),
        (attention, "_schedule_configured", True),
        (attention, "_kv_cache_dtype", "fp8"),
        (attention, "skip_sequence_parallel", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, key, value, raising=False)
            assert not laser._supports_layer(layer, group)
    config.parallel_config.tensor_parallel_size = 2
    assert not laser.LaserRequest.supports(config, blocks)
    config.parallel_config.tensor_parallel_size = 1
    attention.attn_backend = None
    assert not laser.LaserRequest.supports(config, blocks)


@pytest.fixture
def hidden(monkeypatch, npu):
    monkeypatch.setattr(dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(dist, "get_backend", lambda group: "hccl")
    return SimpleNamespace(
        device=SimpleNamespace(type="npu"), shape=(9440, 7168), dtype=torch.bfloat16, new_tensor=torch.tensor
    )


@pytest.mark.parametrize(
    "case", ["ready", "fused", "capture", "peer_veto", "wrong_length", "wrong_shard", "wrong_verdict", "unknown_sdk"]
)
@torch.inference_mode()
def test_step_agrees_before_any_exchange(monkeypatch, npu, hidden, case):
    request = laser.LaserRequest(37760, 37736)
    if case == "fused":
        monkeypatch.setenv("MINDIE_SD_FA_TYPE", "fused_attn_score")
    if case == "capture":
        npu.is_current_stream_capturing = lambda: True

    def gather(out, vote, *, group):
        assert case != "capture"
        out.view(4, -1).copy_(vote)
        if case == "wrong_length":
            out.view(4, -1)[2, 2] -= 1
        if case == "wrong_shard":
            assert vote[3].item() == hidden.shape[0]
            out.view(4, -1)[1, 0] = 0
            out.view(4, -1)[1, 3] -= 1
        if case == "wrong_verdict":
            out.view(4, -1)[0, -1] = 1
        if case == "peer_veto":
            out.view(4, -1)[3, 0] = 0

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(laser, "_supports_layer", lambda layer, group: True)
    monkeypatch.setattr(laser, "_resolve_laser", lambda *args: None if case == "unknown_sdk" else torch.mul)
    blocks = [SimpleNamespace(attn=torch.nn.Identity())]
    args = (object(), blocks, hidden, 37760, 37736, torch.tensor([0, 37736, 37760]))
    if case in ("wrong_length", "wrong_shard", "wrong_verdict"):
        with pytest.raises(RuntimeError, match="differs across ranks"):
            request.for_step(*args)
    else:
        assert (request.for_step(*args) is not None) == (case == "ready")


@torch.inference_mode()
def test_verified_request_reuses_admission_only_for_the_same_blocks(monkeypatch, hidden):
    group = object()
    blocks = torch.nn.ModuleList([torch.nn.Module()])
    blocks[0].attn = torch.nn.Identity()
    request = laser.LaserRequest(37760, 37736)
    checks, votes = [], []

    def gather(out, vote, *, group):
        votes.append(vote[0].item())
        out.view(4, -1).copy_(vote)

    def supports(layer, group):
        checks.append(layer)
        return True

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(laser, "_supports_layer", supports)
    monkeypatch.setattr(laser, "_resolve_laser", lambda *args: torch.mul)
    args = (hidden, 37760, 37736, torch.tensor([0, 37736, 37760]))
    first = request.for_step(group, blocks, *args)
    assert first is not None
    request.reverse = SimpleNamespace(ulysses_pg=group)
    request.verified = True
    for _ in range(49):
        step = request.for_step(group, blocks, *args)
        assert step is not None and step is not first and step.buffers is not first.buffers
    assert votes == [1] and checks == [blocks[0].attn]
    with pytest.raises(RuntimeError, match="layout changed"):
        request.for_step(object(), blocks, *args)
    with pytest.raises(RuntimeError, match="layout changed"):
        request.for_step(group, blocks, hidden, 37760, 37735, args[-1])
    wrapped = torch.nn.ModuleList([torch.nn.Module()])
    assert request.for_step(group, wrapped, *args) is None
    assert request.for_step(group, blocks, *args) is None
    assert votes == [1, 0]


@torch.inference_mode()
def test_dynamic_cache_blocks_veto_only_the_current_request(monkeypatch, hidden, tmp_path):
    from vllm_omni.diffusion.models.minimax_h3.quality_policy import MiniMaxH3QualityPolicy

    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="MiniMaxH3Pipeline")
    policy = MiniMaxH3QualityPolicy(config)
    group = object()
    block = torch.nn.Module()
    block.attn = torch.nn.Identity()
    blocks = torch.nn.ModuleList([block])
    wrapper = torch.nn.Module()
    wrapper.transformer_blocks = blocks
    votes = []

    def gather(out, vote, *, group):
        votes.append(vote[0].item())
        out.view(4, -1).copy_(vote)

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(laser, "_supports_layer", lambda layer, group: layer is block.attn)
    monkeypatch.setattr(laser, "_resolve_laser", lambda *args: torch.mul)
    for quality in ("lossless", "high", "lossless"):
        plan = policy.resolve(quality=quality, num_inference_steps=50)
        current = blocks if plan.cache_dit is None else torch.nn.ModuleList([wrapper])
        request = laser.LaserRequest(37760, 37736)
        step = request.for_step(group, current, hidden, 37760, 37736, torch.tensor([0, 37736, 37760]))
        assert (step is None) == (quality == "high")
    assert votes == [1, 0, 1]


@pytest.mark.parametrize("valid", [255, 256, 257, 260])
@torch.inference_mode()
def test_overlap_preserves_head_order_scaling_and_independent_padding(monkeypatch, npu, valid):
    rows = 65
    data = torch.randn(4, rows, 3, 56, 128, dtype=torch.bfloat16)
    data[0, 0, 2, 28, 0] = 131072
    inputs = tuple(x.unsqueeze(0) for x in data[2].unbind(1))
    expected = tuple(x[:, 28:42].unsqueeze(0) for x in data.flatten(0, 1).unbind(1))
    request = laser.LaserRequest(rows * 4, valid)
    exchange = laser.LaserExchange(request, object())
    order: list[str] = []
    references: list[weakref.ReferenceType[torch.Tensor]] = []

    def reference(q, k, v, meta):
        order.append("reference")
        references.extend(weakref.ref(x) for x in (q, k, v))
        return (q / 256).transpose(1, 2).contiguous().transpose(1, 2) * 256

    def dispatch(receive, send, *, group, async_op):
        assert async_op and group is exchange.group and not any(ref() is not None for ref in references)
        i = order.count("send") % 3
        assert send.is_contiguous()
        assert torch.equal(send[:, :, 0], inputs[i][0].view(rows, 4, 14, 128).transpose(0, 1))
        order.append("send")

        def wait():
            receive.copy_(expected[i].reshape_as(receive))
            order.append("wait")

        return SimpleNamespace(wait=wait)

    def kernel(q, k, v, *, scale):
        assert scale == 128**-0.5 * 256**2
        for buf, original, length, dtype in zip(
            (q, k, v), expected, (260, valid, valid), (torch.bfloat16, torch.bfloat16, torch.float16), strict=True
        ):
            assert buf.shape == (1, 14, (length + 255) // 256 * 256, 128) and buf.is_contiguous()
            target = (original[:, :length] / 256).transpose(1, 2).to(dtype)
            assert buf.dtype == dtype and torch.equal(buf[:, :, :length].view(torch.int16), target.view(torch.int16))
            assert not buf[:, :, length:].view(torch.int16).any()
        return q[:, :, :260]

    mul = torch.mul

    def prepare(*args, **kwargs):
        order.append("prepare")
        return mul(*args, **kwargs)

    monkeypatch.setattr(torch, "mul", prepare)
    monkeypatch.setattr(dist, "all_to_all_single", dispatch)
    monkeypatch.setattr(dist, "all_reduce", lambda vote, **kw: order.append("vote"))
    strategy = SimpleNamespace(
        pre_attention=lambda *args: (*(x.clone() for x in expected), args[-1], object()),
        post_attention=lambda out, ctx: out,
    )
    attention = SimpleNamespace(parallel_strategy=strategy, _run_local_attention=reference, softmax_scale=128**-0.5)
    request.kernel = kernel
    meta = AttentionMetadata(extra={"laser_input_scale": 256.0})
    result = exchange.run(attention, *inputs, meta)
    assert request.verified and torch.equal(result, expected[0])
    assert order == ["reference", "send", "wait", "send", "prepare", "wait", "send", "prepare", "wait", "vote"]
    assert torch.equal(exchange.run(attention, *inputs, meta), result)
    assert order.count("reference") == order.count("vote") == 1
    assert order.count("send") == 6


@pytest.mark.parametrize("mismatch", ["peer", "signed_zero", "stride"])
def test_first_use_veto_is_request_local_and_preserves_reference(monkeypatch, npu, mismatch):
    query = torch.zeros(1, 2, 56, 128, dtype=torch.bfloat16)
    reference = query.view(1, 14, 8, 128).transpose(1, 2)
    if mismatch == "stride":
        reference = reference.contiguous()
    request = laser.LaserRequest(8, 7)
    exchange = laser.LaserExchange(request, object())
    request.kernel = lambda q, k, v, scale: (-q if mismatch == "signed_zero" else q)[:, :, :8]

    def veto(vote, *, op, group):
        assert group is exchange.group and op == dist.ReduceOp.MIN
        assert vote.item() == int(mismatch == "peer")
        vote.zero_()

    monkeypatch.setattr(dist, "all_reduce", veto)
    monkeypatch.setattr(laser, "_exchange_qkv", lambda *args: None)
    strategy = SimpleNamespace(pre_attention=lambda *args: (*args, object()), post_attention=lambda out, ctx: out)

    class Attention:
        parallel_strategy = strategy
        softmax_scale = 128**-0.5

        def _run_local_attention(self, *args):
            return reference

        def __call__(self, *args):
            return query

    args = (Attention(), query, query, query, AttentionMetadata(extra={"laser_input_scale": 256.0}))
    assert exchange.run(*args) is reference
    assert request.verified is False
    assert not exchange.buffers
    assert exchange.run(*args) is query
    assert laser.LaserRequest(8, 7).verified is None


@pytest.mark.parametrize("fail", ["send", "wait", "prepare"])
def test_exchange_failure_drains_outstanding_work_without_retry(monkeypatch, fail):
    calls = []

    def wait():
        calls.append("wait")
        if fail == "wait":
            raise RuntimeError(fail)

    def submit(*args, **kwargs):
        calls.append("send")
        if fail == "send":
            raise RuntimeError(fail)
        return SimpleNamespace(wait=wait)

    def prepare(*args, **kwargs):
        raise RuntimeError("prepare")

    monkeypatch.setattr(dist, "all_to_all_single", submit)
    monkeypatch.setattr(torch, "mul", prepare)
    x = torch.zeros(1, 2, 56, 128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=fail):
        laser._exchange_qkv(object(), (x, x, x), [torch.empty(1, 14, 8, 128)], 8, 256.0)
    assert calls == {"send": ["send"], "wait": ["send", "wait"], "prepare": ["send", "wait"] * 2}[fail]
