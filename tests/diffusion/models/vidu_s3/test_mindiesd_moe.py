# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_omni.diffusion.layers import fused_moe
from vllm_omni.diffusion.models.vidu_s3 import moe_backbone
from vllm_omni.diffusion.models.vidu_s3.weights import load_weights
from vllm_omni.platforms.npu.layers.moe.mindiesd_moe import MindIESDFusedMoE

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def backend(monkeypatch):
    kernel = Mock()

    def fused(*, activation, **kwargs):
        return kernel(activation=activation, **kwargs)

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_moe=fused))
    monkeypatch.setattr(fused_moe.current_omni_platform, "create_diffusion_fused_moe", MindIESDFusedMoE)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    return kernel


def test_mindiesd_requires_non_gated_gelu(monkeypatch, backend):
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_moe=lambda hidden_states: hidden_states))
    with pytest.raises(RuntimeError, match="GELU"):
        moe_backbone.MoE(8, 8, 16, 2, object(), quantized=False, parallel_mode="ep")


def test_pre_routed_requires_platform_support(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    monkeypatch.setattr(fused_moe.current_omni_platform, "create_diffusion_fused_moe", lambda **kwargs: None)
    with pytest.raises(ValueError, match="pre-routed"):
        moe_backbone.MoE(8, 8, 16, 2, object(), quantized=False, parallel_mode="ep")


@pytest.mark.parametrize(
    "mode,backend_name,error",
    [("unknown", "native", "moe_parallel_mode"), ("tp", "unknown", "moe_backend"), ("ep", "native", "EP requires")],
)
def test_moe_rejects_invalid_backend_selection(mode, backend_name, error):
    with pytest.raises(ValueError, match=error):
        moe_backbone.MoE(8, 8, 16, 2, quantized=False, parallel_mode=mode, moe_backend=backend_name)


@pytest.mark.parametrize("size,experts,quantized", [(1, 8, False), (2, 8, False), (4, 6, False), (4, 8, True)])
def test_ep_rejects_invalid_layout(monkeypatch, size, experts, quantized):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: size)
    with pytest.raises(ValueError, match="four ranks"):
        moe_backbone.MoE(8, experts, 16, 2, object(), quantized=quantized, parallel_mode="ep")


@pytest.mark.parametrize("sharded", [True, False])
@pytest.mark.parametrize("mode", ["tp", "ep"])
def test_mindiesd_reuses_routes_and_reduces_once(monkeypatch, sharded, mode, backend):
    group = object()
    factory = Mock(wraps=MindIESDFusedMoE)
    monkeypatch.setattr(fused_moe.current_omni_platform, "create_diffusion_fused_moe", factory)
    model = moe_backbone.MoE(8, 8, 16, 2, group, quantized=False, parallel_mode=mode, moe_backend="fused")
    assert factory.call_args.kwargs["intermediate_size"] == 16
    assert factory.call_args.kwargs["renormalize"] is False
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 4], [7, 1], [3, 5], [1, 0]])
    scores = torch.rand(4, 2)
    partial = torch.randn_like(x)
    fused = backend
    fused.return_value = partial
    assert not list(model.runner.state_dict())
    monkeypatch.setattr(model.router, "forward", lambda hidden: (scores, ids))
    monkeypatch.setattr(moe_backbone, "gather_sequence", lambda *args: x)
    scatter, reduce = Mock(return_value=partial[:1]), Mock()
    monkeypatch.setattr(moe_backbone, "reduce_scatter_sequence", scatter)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    counts = (1, 1, 1, 1) if sharded else None
    result = model(x[:1] if sharded else x, counts)
    assert fused.call_count == 1
    args = fused.call_args.kwargs
    assert args["hidden_states"] is x and args["router_logits"].shape == (4, 8)
    assert args["activation"] == "gelu"
    assert args["num_experts"] == 8 and args["top_k"] == 2
    experts, width = (8, 4) if mode == "tp" else (2, 16)
    assert args["w13_weight"].shape == (experts, 8, width)
    assert args["w2_weight"].shape == (experts, width, 8)
    assert args["dispatcher_type"] == "static" and not args["use_fused_op"]
    assert args["tp_group"] is (group if mode == "tp" else None)
    assert args["ep_group"] is (group if mode == "ep" else None)
    assert not args["inputs_sharded"] and not args["reduce_routed_out"]
    weights, indices = args["custom_routing_function"](gating_output=args["router_logits"])
    assert weights is scores and indices is ids
    if sharded:
        scatter.assert_called_once_with(partial, counts, group)
        reduce.assert_not_called()
        torch.testing.assert_close(result, partial[:1])
    else:
        reduce.assert_called_once_with(partial, group=group)
        scatter.assert_not_called()
        assert result is partial


@pytest.mark.parametrize("size,quantized", [(1, False), (2, False), (4, True)])
def test_mindiesd_tp_requires_four_ranks_and_bf16(monkeypatch, size, quantized):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: size)
    with pytest.raises(ValueError, match="four ranks and BF16"):
        moe_backbone.MoE(8, 8, 16, 2, object(), quantized=quantized, moe_backend="fused")


def test_tp_experts_keep_ffn_shards(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    model = moe_backbone.MoE(8, 8, 16, 2, object(), quantized=False)
    assert model.runner is None
    assert not model.expert_parallel
    assert model.experts.linear_fc1.weight.shape == (8, 8, 4)
    assert model.experts.linear_fc2.weight.shape == (8, 4, 8)


@pytest.fixture
def mxfp8_backend(monkeypatch, backend):
    monkeypatch.setitem(sys.modules, "mindiesd.quantization.config", SimpleNamespace(QuantConfig=dict))
    monkeypatch.setitem(
        sys.modules, "mindiesd.quantization.mode", SimpleNamespace(QuantAlgorithm=SimpleNamespace(W8A8_MXFP8="mx"))
    )
    monkeypatch.setitem(
        sys.modules, "mindiesd.utils.get_platform", SimpleNamespace(get_npu_device=lambda: SimpleNamespace(name="A5"))
    )
    return backend


def _save_experts(path, up, down):
    save_file(
        {
            "linear_fc1.weight": torch.stack(up.chunk(4, dim=2)),
            "linear_fc2.weight": torch.stack(down.chunk(4, dim=1)),
        },
        path,
    )


@pytest.mark.parametrize("mode", ["tp", "ep"])
@pytest.mark.parametrize("counts", [(1, 1, 1, 1), (1, 2, 1, 2)])
def test_four_rank_exact_gelu(tmp_path, monkeypatch, backend, mode, counts):
    generator = torch.Generator().manual_seed(42)
    up = torch.randn(8, 8, 16, generator=generator).bfloat16()
    down = torch.randn(8, 16, 8, generator=generator).bfloat16()
    path = tmp_path / "experts.safetensors"
    _save_experts(path, up, down)
    x = torch.randn(sum(counts), 8, generator=generator)

    def route(rows):
        logits, ids = rows[:, :6].topk(2)
        return logits.softmax(-1), ids

    scores, ids = route(x)
    dense = F.gelu(x @ up.float(), approximate="none") @ down.float()
    expected = (dense[ids, torch.arange(len(x))[:, None]] * scores.unsqueeze(-1)).sum(1)

    def local_kernel(*, hidden_states, w13_weight, w2_weight, custom_routing_function, ep_group, **kwargs):
        weights, indices = custom_routing_function()
        start = ep_group.rank * len(w13_weight) if ep_group is not None else 0
        out = torch.zeros_like(hidden_states)
        for expert, (w1, w2) in enumerate(zip(w13_weight, w2_weight, strict=True), start):
            rows, slots = torch.where(indices == expert)
            values = F.gelu(hidden_states[rows] @ w1.float()) @ w2.float()
            out[rows] += values * weights[rows, slots, None]
        return out

    backend.side_effect = local_kernel
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(moe_backbone, "gather_sequence", lambda *args: x)
    partials = []
    for rank in range(4):
        group = SimpleNamespace(rank=rank)
        model = moe_backbone.MoE(8, 8, 16, 2, group, quantized=False, parallel_mode=mode, moe_backend="fused")
        load_weights(model.experts, path, tp_rank=rank, tp_size=4)
        monkeypatch.setattr(model.router, "forward", route)
        partials.append(model(x))
        chunks = []
        for dest, chunk in enumerate(x.split(counts)):
            monkeypatch.setattr(
                moe_backbone, "reduce_scatter_sequence", lambda y, sizes, group, d=dest: y.split(sizes)[d]
            )
            chunks.append(model.editing_targets(chunk, counts))
        torch.testing.assert_close(torch.cat(chunks), partials[-1])
    if mode == "ep":
        assert not partials[-1].count_nonzero()
    torch.testing.assert_close(torch.stack(partials).sum(0), expected)


def test_fused_moe_rejects_partial_mxfp8_experts(monkeypatch, backend):
    from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    config = DiffusionMXFP8Config(ignored_layers=["block.x_mlp.experts.linear_fc2"])
    projections = ViduProjections(config, prefix="block.x_mlp")
    with pytest.raises(ValueError, match="matching FC1 and FC2 precision"):
        moe_backbone.MoE(64, 8, 128, 2, object(), quantized=False, parallel_mode="ep", projections=projections)


@pytest.mark.parametrize("rank", range(4))
def test_ep_online_weights_reach_routed_kernel(tmp_path, monkeypatch, mxfp8_backend, rank):
    from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)

    def quantize(matrix, mode):
        assert mode == "mxfp8"
        return matrix.to(torch.float8_e4m3fn), matrix[:, ::32].to(torch.uint8)

    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.platforms.npu.layers.moe.expert_weight_quantization",
        SimpleNamespace(quantize_expert_weight=quantize),
    )
    model = moe_backbone.MoE(
        64,
        8,
        128,
        2,
        object(),
        quantized=False,
        parallel_mode="ep",
        projections=ViduProjections(config=DiffusionMXFP8Config(), prefix="block.x_mlp"),
    )
    generator = torch.Generator().manual_seed(42)
    up = torch.randint(0, 9, (8, 64, 128), generator=generator).bfloat16()
    down = torch.randint(0, 9, (8, 128, 64), generator=generator).bfloat16()
    path = tmp_path / "experts.safetensors"
    _save_experts(path, up, down)
    load_weights(model.experts, path, tp_rank=rank, tp_size=4)
    assert model.runner.local_weights.quant_mode == "mxfp8"
    model.runner.forward_routed(torch.zeros(1, 64, dtype=torch.bfloat16), torch.ones(1, 2), torch.tensor([[0, 1]]))
    args = mxfp8_backend.call_args.kwargs
    for key, projection, full in (
        ("w13_weight", model.experts.linear_fc1, up),
        ("w2_weight", model.experts.linear_fc2, down),
    ):
        local = full.chunk(4)[rank]
        scales = local[:, ::32].reshape(2, -1, 2, local.size(2)).transpose(2, 3)
        assert args[key] is projection.weight
        assert args[key + "_scale"] is projection.scale
        torch.testing.assert_close(args[key].float(), local.float(), rtol=0, atol=0)
        torch.testing.assert_close(args[key + "_scale"], scales.to(torch.uint8))


@pytest.mark.parametrize(
    "change, error",
    [
        ({"renormalize": True}, "renormalize=False"),
        ({"tp_size": 1}, "tp_size"),
        ({"dp_size": 1}, "dp_size"),
        ({"pcp_size": 1}, "pcp_size"),
        ({"group": None}, "process group"),
        ({"num_experts": 9}, "evenly partitioned"),
        ({"ep": False, "intermediate_size": 17}, "evenly partitioned"),
        ({"hidden_size": 16}, "FC1/FC2 shapes"),
        ({"intermediate_size": 16}, "FC1/FC2 shapes"),
        ({"down": (2, 8, 4)}, "FC1/FC2 shapes"),
    ],
)
def test_local_expert_contract(backend, change, error):
    options = {"num_experts": 8, "hidden_size": 8, "intermediate_size": 4, "renormalize": False, **change}
    up = SimpleNamespace(weight=torch.empty(2, 8, 4))
    down = SimpleNamespace(weight=torch.empty(options.pop("down", (2, 4, 8))))
    local = fused_moe.LocalExpertWeights(up, down, options.pop("group", object()), options.pop("ep", True))
    with pytest.raises(ValueError, match=error):
        fused_moe.FusedMoE(top_k=2, activation="gelu_no_mul", reduce_results=False, local_weights=local, **options)


@pytest.mark.parametrize("activation", ["gelu_no_mul", MoEActivation.GELU_NO_MUL])
def test_bf16_experts_ignore_unrelated_scale(backend, activation):
    projection = SimpleNamespace(weight=torch.zeros(2, 4, 4, dtype=torch.bfloat16), scale=1.0)
    runner = fused_moe.FusedMoE(
        num_experts=2,
        top_k=1,
        hidden_size=4,
        intermediate_size=16,
        activation=activation,
        renormalize=False,
        reduce_results=False,
        local_weights=fused_moe.LocalExpertWeights(projection, projection, object(), False),
    )
    runner.forward_routed(torch.zeros(1, 4, dtype=torch.bfloat16), torch.ones(1, 1), torch.tensor([[0]]))
    args = backend.call_args.kwargs
    assert args["quant_config"] is args["w13_weight_scale"] is args["w2_weight_scale"] is None


@pytest.mark.parametrize("ep", [False, True])
def test_mindiesd_mxfp8_scales_and_activation(ep, mxfp8_backend):
    backend = mxfp8_backend
    group = object()
    experts, width = (2, 16) if ep else (8, 4)
    up = SimpleNamespace(weight=torch.empty(experts, 8, width, dtype=torch.float8_e4m3fn))
    down = SimpleNamespace(weight=torch.empty(experts, width, 8, dtype=torch.float8_e4m3fn))
    runner = fused_moe.FusedMoE(
        num_experts=8,
        top_k=2,
        hidden_size=8,
        intermediate_size=16,
        activation="gelu_no_mul",
        renormalize=False,
        reduce_results=False,
        local_weights=fused_moe.LocalExpertWeights(up, down, group, ep, quant_mode="mxfp8"),
    )
    x = torch.zeros(1, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="both expert scales"):
        runner.forward_routed(x, torch.rand(1, 2), torch.tensor([[1, 3]]))
    up.scale, down.scale = object(), object()
    runner.forward_routed(x, torch.rand(1, 2), torch.tensor([[1, 3]]))
    args = backend.call_args.kwargs
    assert args["ep_group" if ep else "tp_group"] is group
    assert args["quant_config"] == {"quant_algo": "mx"}
    assert args["w13_weight_scale"] is up.scale and args["w2_weight_scale"] is down.scale
    assert args["activation"] == "gelu"
    assert args["use_fused_op"] is False
    down.weight = down.weight.bfloat16()
    with pytest.raises(ValueError, match="precision pair"):
        runner.forward_routed(x, torch.rand(1, 2), torch.tensor([[1, 3]]))
    assert backend.call_count == 1


@pytest.mark.parametrize("parallel_mode", ["tp", "ep"])
def test_projection_policy_is_independent_of_placement(monkeypatch, parallel_mode, backend):
    from vllm_omni.diffusion.models.vidu_s3 import layers
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    config = DiffusionMXFP8Config(ignored_layers=["block.x_mlp.experts.linear_fc1", "block.x_mlp.experts.linear_fc2"])
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    linear = Mock(side_effect=lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(layers, "ViduOnlineLinear", linear)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(moe_backbone, "build_vidu_attention", Mock(return_value=torch.nn.Identity()))
    block = moe_backbone.MoEBlock(
        32,
        4,
        ffn=64,
        condition_ffn=64,
        num_experts=8,
        expert_hidden_size=16,
        top_k=2,
        reference_embeddings=2,
        avatar=True,
        first=False,
        last=False,
        tp_group=object(),
        quantized=False,
        moe_parallel_mode=parallel_mode,
        moe_backend="fused",
        projections=layers.ViduProjections(config=config, prefix="block"),
    )
    assert isinstance(block.x_mlp.experts.linear_fc1, moe_backbone.GroupedBF16Linear)
    assert isinstance(block.x_mlp.experts.linear_fc2, moe_backbone.GroupedBF16Linear)
    configs = {call.kwargs["prefix"]: call.kwargs["quant_config"] for call in linear.call_args_list}
    for name in ("self_attention.x_qkv", "self_attention.c_proj", "c_mlp.linear_fc1", "a_mlp.linear_fc2"):
        assert configs[f"block.{name}"] is config
