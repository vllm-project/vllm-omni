# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for MAGI-2 checkpoint ownership and the MindIE-SD interface."""

import json
import sys

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.magi2 import attention, sd
from vllm_omni.diffusion.models.magi2 import modeling_magi2 as model
from vllm_omni.diffusion.models.magi2 import pipeline_magi2 as pipeline
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler, packed_attention_with_sink
from vllm_omni.diffusion.models.magi2.common_layers import Magi2GroupedLinear
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2MoEConfig, Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoEConfig
from vllm_omni.diffusion.models.magi2.layers.npu.preview_mh_moe import Magi2MultiHeadMoE
from vllm_omni.diffusion.models.magi2.magi_compile_integration import Magi2CompilerSettings
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.platforms.npu.quant import mx_weight
from vllm_omni.platforms.npu.quant.mx_weight import GroupedMXWeightSpec
from vllm_omni.quantization import mxfp4_config, mxfp8_config
from vllm_omni.quantization.factory import build_quant_config, resolve_quant_config_from_disk

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def platform(mocker, monkeypatch):
    mocker.patch("vllm_omni.platforms.npu.is_a5", return_value=True)
    fake = mocker.Mock()
    fake.is_npu.return_value = True
    fake.get_torch_device.return_value = torch.device("cpu")
    for module in (pipeline, sd, mxfp4_config, mxfp8_config):
        monkeypatch.setattr(module, "current_omni_platform", fake)
    return fake


def _offline(method="mxfp4", **kwargs):
    return build_quant_config(method, **{f"is_checkpoint_{method}_serialized": True}, **kwargs)


def _mixed(offline=False):
    return build_quant_config(
        {
            "transformer": {"method": "mxfp4", "mxfp4_scale_alg": 2, "is_checkpoint_mxfp4_serialized": offline},
            "transformer.shared_experts": {"method": "mxfp8", "is_checkpoint_mxfp8_serialized": offline},
        }
    )


def _tiny_config(use_sd_bf16_moe=False):
    return Magi2PreviewConfig(
        use_sd_bf16_moe=use_sd_bf16_moe,
        num_layers=2,
        hidden_size=128,
        head_dim=64,
        num_query_groups=2,
        multimodal_layers=(0,),
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=4,
            top_k=2,
            layers=(1,),
            expert_intermediate_size=256,
            shared_expert_intermediate_size=128,
            modality_shared_expert_intermediate_size=128,
        ),
    )


def _tiny(quant):
    return model.Magi2PreviewTransformer(
        _tiny_config(use_sd_bf16_moe=quant is None), quant_config=quant, kv_quant_dtype="mxfp8"
    )


def _write_config(root, config):
    path = root / "preview/config.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"quantization_config": config}))
    return path


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
def test_resolve_serialized_preview(tmp_path, method):
    disk = {
        "quant_method": method,
        f"is_checkpoint_{method}_serialized": True,
        "ignored_layers": ["transformer.block.layers.0.attention.linear_g"],
    }
    path = _write_config(tmp_path, disk)
    od = OmniDiffusionConfig()
    for active in (None, build_quant_config({"transformer": {"method": method}, "default": None})):
        od.quantization_config = active
        config = pipeline._resolve_magi2_quant_config(od, tmp_path)
        assert config.ignored_layers == disk["ignored_layers"]
        layer = Magi2GroupedLinear(128, 128, quant_config=config, prefix="transformer.proj")
        assert layer.mx_method.spec == GroupedMXWeightSpec(method, offline=True)
        assert layer.mx_method.spec.act_quant == ("fp4" if method == "mxfp4" else "fp8")
    assert json.loads(path.read_text())["quantization_config"] == disk
    od.quantization_config = build_quant_config("mxfp8" if method == "mxfp4" else "mxfp4")
    with pytest.raises(ValueError, match="quant_method"):
        pipeline._resolve_magi2_quant_config(od, tmp_path)
    od.quantization_config = build_quant_config({"transformer": None, "default": "mxfp8"})
    with pytest.raises(ValueError, match="disabled"):
        pipeline._resolve_magi2_quant_config(od, tmp_path)


@pytest.mark.parametrize("activation", ["fp4", "fp8"])
def test_preview_mxfp4_auto_detection_matches_shared_resolver(tmp_path, activation):
    disk = {"quant_method": "mxfp4", "act_quant": activation}
    _write_config(tmp_path, disk)
    with pytest.raises(TypeError, match="act_quant"):
        resolve_quant_config_from_disk(None, disk)
    with pytest.raises(TypeError, match="act_quant"):
        pipeline._resolve_magi2_quant_config(OmniDiffusionConfig(), tmp_path)


@pytest.mark.parametrize("policy", ["auto", "online", "offline"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("activation", ["fp4", "fp8"])
def test_preview_mixed_policy_rejects_activation_override(tmp_path, policy, shared, activation):
    offline = policy == "offline"
    active = None if policy == "auto" else _mixed(offline)
    disk = {
        "quant_method": "mxfp4",
        "is_checkpoint_mxfp4_serialized": offline,
        "mxfp4_scale_alg": 2,
        "shared_experts": {"quant_method": "mxfp8", "is_checkpoint_mxfp8_serialized": offline},
    }
    target = disk["shared_experts"] if shared else disk
    target["act_quant"] = activation
    _write_config(tmp_path, disk)
    with pytest.raises(TypeError, match="act_quant"):
        pipeline._resolve_magi2_quant_config(OmniDiffusionConfig(quantization_config=active), tmp_path)


def test_reject_w4a8_checkpoint(tmp_path):
    _write_config(tmp_path, {"quant_method": "w4a8_mxfp4", "is_checkpoint_mxfp4_serialized": True})
    with pytest.raises(ValueError, match="Unknown quantization method"):
        pipeline._resolve_magi2_quant_config(OmniDiffusionConfig(), tmp_path)


@pytest.mark.parametrize("override", [None, {"method": "mxfp8"}])
def test_reject_nested_transformer_overrides(tmp_path, override):
    config = build_quant_config(
        {"transformer": {"method": "mxfp4"}, "transformer.block.layers.0.attention.linear_g": override}
    )
    with pytest.raises(ValueError, match="ignored_layers"):
        pipeline._resolve_magi2_quant_config(OmniDiffusionConfig(quantization_config=config), tmp_path)


@pytest.mark.parametrize("selector", ["diffusion_kv_cache_skip_layer_indices", "diffusion_kv_cache_skip_step_indices"])
def test_reject_packed_attention_skip_selectors(selector):
    config = OmniDiffusionConfig(diffusion_kv_cache_dtype="mxfp8")
    setattr(config, selector, {0})
    with pytest.raises(ValueError, match="cannot skip layers or steps"):
        pipeline._resolve_kv_quant_dtype(config)
    setattr(config, selector, set())
    assert pipeline._resolve_kv_quant_dtype(config) == "mxfp8"


def test_reject_unsupported(platform, tmp_path):
    od = OmniDiffusionConfig(quantization_config=build_quant_config("int8"))
    od.diffusion_kv_cache_dtype = "int8"
    with pytest.raises(NotImplementedError, match="MXFP4"):
        pipeline._resolve_magi2_quant_config(od, tmp_path)
    with pytest.raises(NotImplementedError, match="MXFP8"):
        pipeline._resolve_kv_quant_dtype(od)
    od.quantization_config = build_quant_config("mxfp8")
    od.diffusion_kv_cache_dtype = "mxfp8"
    assert pipeline._resolve_kv_quant_dtype(od) == "mxfp8"
    platform.is_npu.return_value = False
    with pytest.raises(NotImplementedError, match="Ascend"):
        pipeline._resolve_magi2_quant_config(od, tmp_path)
    with pytest.raises(NotImplementedError, match="Ascend"):
        pipeline._resolve_kv_quant_dtype(od)


@pytest.mark.parametrize("method,width,dtype", [("mxfp4", 64, torch.uint8), ("mxfp8", 128, torch.float8_e4m3fn)])
def test_tp_qkv_and_row_shards(method, width, dtype):
    tp = Magi2ParallelGroup(None, 2, 1)
    qkv = Magi2GroupedLinear(
        128,
        16,
        num_experts=2,
        parallel_mode="column",
        qkv_splits=(8, 4, 4),
        tp_group=tp,
        quant_config=_offline(method),
        prefix="qkv",
    )
    row = Magi2GroupedLinear(
        128, 16, num_experts=2, parallel_mode="row", tp_group=tp, quant_config=_offline(method), prefix="row"
    )
    for name, cols, kind in (("weight", width, dtype), ("weight_scale", 4, torch.uint8)):
        data = torch.arange(32 * cols).reshape(32, cols).to(torch.uint8)
        tensor = data.view(kind)
        shard = getattr(qkv, name).checkpoint_weight_transform(tensor)
        expected = data.view(2, 16, cols)[:, [4, 5, 6, 7, 10, 11, 14, 15]].reshape(-1, cols)
        assert torch.equal(shard.view(torch.uint8), expected)
        shard = getattr(row, name).checkpoint_weight_transform(tensor)
        assert torch.equal(shard.view(torch.uint8), data[:, cols // 2 :])


@pytest.mark.parametrize("method,cols,dtype", [("mxfp4", 32, torch.uint8), ("mxfp8", 64, torch.float8_e4m3fn)])
def test_strict_offline_load(method, cols, dtype):
    name = "transformer.block.layers.0.attention.linear_g"
    layer = _tiny(_offline(method, ignored_layers=[name]))
    assert layer.block.layers[0].attention.linear_g.mx_method is None
    gate = layer.block.layers[1].mlp.moe_mlp.W_gate
    assert gate.shape == (8, 256, cols) and gate.dtype == dtype
    assert layer.block.layers[1].mlp.moe_mlp.W_down_scale.shape == (8, 64, 8)
    weights = {k: torch.zeros_like(v) for k, v in layer.state_dict().items()}
    key = "block.layers.1.mlp.moe_mlp.W_up_scale"
    weights[key].fill_(125)
    weight = "block.layers.1.mlp.moe_mlp.W_gate"
    weights[weight].view(torch.uint8).random_(0, 256)
    loaded = layer.load_weights(("transformer." + k, v) for k, v in reversed(weights.items()))
    assert loaded == set(weights)
    assert torch.equal(layer.state_dict()[key], weights[key])
    assert torch.equal(gate.view(torch.uint8), weights[weight].view(torch.uint8))
    for part in (weight, key):
        original = weights[part]
        for delta in (-1, 1):
            weights[part] = original.new_zeros((original.shape[0] + delta, *original.shape[1:]))
            with pytest.raises(ValueError, match="expert rows"):
                layer.load_weights(weights.items())
        weights[part] = original
    with pytest.raises(ValueError, match="requires"):
        layer.load_weights([(weight, weights[weight].bfloat16())])
    with pytest.raises(ValueError, match="uint8"):
        layer.load_weights([(key, weights[key].float())])
    weights.pop(key)
    with pytest.raises(ValueError, match="missing"):
        layer.load_weights(weights.items())
    with pytest.raises(ValueError, match="ignored_layers"):
        _tiny(_offline(method, ignored_layers=["block.layers.0.attention.linear_g"]))


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
def test_disk_online_shard_uses_worker_device_for_cpu_offload(tmp_path, platform, monkeypatch, method):
    _write_config(tmp_path, {"quant_method": method})
    od = OmniDiffusionConfig(enable_layerwise_offload=True)
    config = pipeline._resolve_magi2_quant_config(od, tmp_path)
    linear = Magi2GroupedLinear(128, 16, device="cpu", quant_config=config, prefix="transformer.proj")
    platform.get_torch_device.return_value = torch.device("meta")
    data = torch.ones_like(linear.weight.view(torch.uint8)).view(linear.weight.dtype)
    scales = torch.full_like(linear.weight_scale, 127)

    def prepare(spec, shard):
        assert shard.device.type == "meta"
        assert not spec.offline
        return data, scales

    monkeypatch.setattr(GroupedMXWeightSpec, "prepare", prepare)
    linear.mx_method.load_online(linear, "weight", torch.zeros(16, 128, dtype=torch.bfloat16))
    platform.get_torch_device.assert_called_once_with()
    assert linear.weight.is_cpu and linear.weight_scale.is_cpu
    assert torch.equal(linear.weight.view(torch.uint8), data.view(torch.uint8))
    assert torch.equal(linear.weight_scale, scales)


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
def test_online_to_serialized_roundtrip(mocker, monkeypatch, tmp_path, method):
    def quantize(flat, *args, **kwargs):
        rows, k = flat.shape
        raw = flat.contiguous().view(torch.uint8)[:, 1::2]
        if method == "mxfp4":
            data = raw[:, ::2].contiguous()
        else:
            data = raw.contiguous().view(torch.float8_e4m3fn)
        return data, raw[:, ::32].contiguous().view(rows, k // 32)

    npu = mocker.Mock()
    npu.npu_dynamic_mx_quant.side_effect = quantize
    experts = mocker.Mock()
    experts.quantize_expert_weight.side_effect = quantize
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu.layers.moe.expert_weight_quantization", experts)
    monkeypatch.setattr(mx_weight, "is_a5", lambda device: True)
    reference = _tiny(None)
    floating = reference.state_dict()
    for x in floating.values():
        if x.is_floating_point():
            x.normal_()
    online = _tiny(build_quant_config(method))
    scale_name = "block.layers.1.mlp.moe_mlp.W_gate_scale"
    with pytest.raises(ValueError, match="unexpected"):
        online.load_weights([(scale_name, online.state_dict()[scale_name])])
    assert online.load_weights(floating.items()) == set(online.state_dict())
    kernel = npu.npu_dynamic_mx_quant if method == "mxfp4" else experts.quantize_expert_weight
    assert kernel.call_count == sum(len(m.mx_method.shapes) for m in online.modules() if getattr(m, "mx_method", None))
    path = tmp_path / "mx.pt"
    torch.save(online.state_dict(), path)
    kernel.reset_mock()
    offline = _tiny(_offline(method))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert offline.load_weights(reversed(saved.items())) == set(saved)
    kernel.assert_not_called()
    for name, tensor in offline.state_dict().items():
        assert tensor.dtype == saved[name].dtype
        assert torch.equal(tensor.contiguous().view(torch.uint8), saved[name].contiguous().view(torch.uint8)), name


def _inputs():
    from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher

    x = torch.randn(5, 128, dtype=torch.bfloat16)
    return x, ModalityDispatcher(torch.tensor([0, 0, 2, 2, 2]), 3)


@pytest.fixture
def backend(mocker, monkeypatch):
    ops = mocker.Mock(spec_set=["local_moe_ffn_bf16", "local_moe_ffn_mixed_w4a4_w8a8"])
    monkeypatch.setitem(sys.modules, "mindiesd.layers.mhmoe", ops)
    return ops


def test_sd_mx_moe_contract(backend):
    layer = _tiny(_mixed()).layers[1].mlp
    for mod in (layer.shared_expert_fc1, layer.modality_specific_shared_expert_fc1):
        for param in (mod.weight, mod.weight_scale):
            param.view(torch.uint8).copy_(torch.arange(param.shape[0], dtype=torch.uint8)[:, None])
    moe = layer.moe_mlp
    moe.gate.detach().zero_()
    moe.router.expert_bias_ema.view(2, 4)[:, 1::2] = 10
    x, dispatcher = _inputs()
    routed = torch.randn_like(x)
    op = backend.local_moe_ffn_mixed_w4a4_w8a8
    op.return_value = (routed.view(5, 2, 64), x)
    actual, shared = layer.run_experts(x, routed, dispatcher)
    torch.testing.assert_close(actual, routed)
    assert shared is x
    op.assert_called_once()
    args, kw = op.call_args
    assert args[0].shape == (5, 2, 64)
    assert not {"fused", "weight_dtype", "act_dtype", "scale_alg", "router_weight"}.intersection(kw)
    assert kw["num_experts"] == 4 and kw["topk_indices"].dtype == torch.int32
    assert (kw["topk_indices"].sort().values == torch.tensor([1, 3])).all()
    torch.testing.assert_close(kw["topk_probs"], torch.full((2, 5, 2), 4.9 / 2))
    assert moe.mx_method.spec == GroupedMXWeightSpec("mxfp4", scale_alg=2)
    for name in ("gate", "up", "down"):
        assert kw[f"w_{name}"] is getattr(moe, f"W_{name}")
        assert kw[f"w_{name}_scale"] is getattr(moe, f"W_{name}_scale")
    assert kw["x_shared"] is x and kw["shared_group_sizes"] == [2, 0, 3]
    for idx in (1, 2):
        for suffix, arg in (("weight", f"w_shared_fc{idx}"), ("weight_scale", f"w_shared_fc{idx}_scale")):
            first = getattr(getattr(layer, f"shared_expert_fc{idx}"), suffix)
            other = getattr(getattr(layer, f"modality_specific_shared_expert_fc{idx}"), suffix)
            assert kw[arg].shape[0] == 4 and kw[arg].is_contiguous()
            assert kw[arg].dtype == torch.uint8
            expected = torch.cat([first.view(torch.uint8), other.view(torch.uint8)]).view_as(kw[arg])
            if idx == 1:
                expected = torch.cat((expected[:, ::2], expected[:, 1::2]), dim=1)
            assert torch.equal(kw[arg], expected)


@pytest.mark.parametrize("mixed", [False, True])
def test_missing_sd_operator_never_falls_back(backend, mixed):
    name = "local_moe_ffn_mixed_w4a4_w8a8" if mixed else "local_moe_ffn_bf16"
    delattr(backend, name)
    x, dispatcher = _inputs()
    layer = _tiny(_mixed() if mixed else None).layers[1].mlp
    with pytest.raises(RuntimeError, match=name):
        layer.run_experts(x, x, dispatcher)


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
def test_preflight_rejects_uniform_preview_experts(method):
    with pytest.raises(ValueError, match="no uniform MX"):
        pipeline._check_preview_moe_backend(build_quant_config(method))


def test_backend_preflight(mocker, monkeypatch):
    path = "mindiesd.layers.mhmoe"
    group = Magi2ParallelGroup(None, 1, 0)
    monkeypatch.setitem(sys.modules, path, None)
    assert not pipeline._use_sd_moe(group, None)
    with pytest.raises(RuntimeError, match="MindIE-SD"):
        pipeline._check_preview_moe_backend(_mixed())
    backend = mocker.Mock()
    common = mocker.Mock()
    monkeypatch.setitem(sys.modules, path, backend)
    monkeypatch.setitem(sys.modules, path + ".mhmoe_common", common)
    check = common.is_op_backend_available
    check.return_value = False
    assert not pipeline._use_sd_moe(group, None)
    with pytest.raises(RuntimeError, match="Ascend 950"):
        pipeline._check_preview_moe_backend(_mixed())
    check.return_value = True
    pipeline._check_preview_moe_backend(_mixed())
    check.assert_called_with("local_moe_ffn_mixed_w4a4_w8a8", "aclnnLocalMoeFfnMixedW4a4W8a8")
    assert pipeline._use_sd_moe(group, None)
    check.assert_called_with("local_moe_ffn_bf16", "aclnnLocalMoeFfnBf16")
    agree = mocker.patch("vllm_omni.diffusion.models.magi2.attention_parallel.agree_enabled", return_value=False)
    assert not pipeline._use_sd_moe(group, None)
    agree.assert_called_once_with(group, True)


def test_registered_backend_on_non_a5(mocker, monkeypatch):
    path = "mindiesd.layers.mhmoe"
    backend = mocker.Mock()
    common = mocker.Mock()
    common.is_op_backend_available.return_value = True
    monkeypatch.setitem(sys.modules, path, backend)
    monkeypatch.setitem(sys.modules, path + ".mhmoe_common", common)
    mocker.patch("vllm_omni.platforms.npu.is_a5", return_value=False)
    assert not pipeline._use_sd_moe(Magi2ParallelGroup(None, 1, 0), None)
    with pytest.raises(RuntimeError, match="Ascend 950"):
        pipeline._check_preview_moe_backend(_mixed())
    common.is_op_backend_available.assert_not_called()


@pytest.fixture
def preview_startup(tmp_path, mocker, monkeypatch, platform):
    platform.device_type = "meta"
    monkeypatch.setitem(sys.modules, "mindiesd.layers.mhmoe", None)
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    monkeypatch.setattr(pipeline, "MAGI2_PREVIEW_CONFIG", _tiny_config())
    mocker.patch.object(torch.accelerator, "current_device_index", return_value=0)
    mocker.patch.object(torch, "use_deterministic_algorithms")
    mocker.patch.object(pipeline, "_validate_native_topology")
    mocker.patch.object(pipeline, "_resolve_checkpoint_root", return_value=tmp_path)
    mocker.patch.object(pipeline, "get_magi2_replica_group", return_value=Magi2ParallelGroup(None, 2, 1))
    mocker.patch.object(pipeline, "_npu_options", return_value=_tiny_config().npu)
    mocker.patch.object(pipeline, "offload_streams_blocks", return_value=True)
    mocker.patch.object(pipeline, "resolve_magi2_compiler_settings", return_value=Magi2CompilerSettings())
    plan = mocker.patch.object(pipeline, "resolve_offload").return_value
    plan.strategy = pipeline.OffloadStrategy.DISTRIBUTED_LAYER_WISE
    plan.uses_allgather.return_value = False
    od = OmniDiffusionConfig(
        model=str(tmp_path),
        dtype=torch.bfloat16,
        custom_pipeline_args={},
        pin_cpu_memory=False,
    )
    return od, plan


def test_preview_cross_card_uses_native_experts(preview_startup, mocker):
    od, _ = preview_startup
    mocker.patch.object(pipeline, "get_head_group_layout", return_value=mocker.sentinel.layout)
    probe = mocker.patch.object(pipeline, "_use_sd_moe", return_value=True)
    transformer = pipeline.Magi2Pipeline(od).transformer
    assert not transformer.layers[1].mlp.fuse_shared
    probe.assert_not_called()
    od.quantization_config = _mixed()
    with pytest.raises(ValueError, match="cross-card expert"):
        pipeline.Magi2Pipeline(od)


@pytest.mark.parametrize("attention", [None, "mxfp8"])
def test_preview_bf16_startup_without_sd(preview_startup, attention):
    od, _ = preview_startup
    od.diffusion_kv_cache_dtype = attention
    transformer = pipeline.Magi2Pipeline(od).transformer
    layer = transformer.layers[1].mlp
    assert isinstance(layer.moe_mlp, model.Magi2MultiHeadMoE)
    assert not layer.fuse_shared
    weights = {name: torch.zeros_like(value) for name, value in transformer.state_dict().items()}
    bias = "block.layers.1.mlp.moe_mlp.router.expert_bias"
    weights[bias + "_ema"].fill_(1)
    transformer.load_weights(weights.items())
    assert torch.equal(layer.moe_mlp.router.expert_bias, weights[bias + "_ema"])
    x, dispatcher = _inputs()
    routed, shared = layer.run_experts(x, x, dispatcher)
    assert shared is x
    assert layer.combine(shared, routed, dispatcher).shape == x.shape


@pytest.mark.parametrize("local_a5", [False, True])
def test_preview_mxfp8_attention_requires_a5_on_every_rank(preview_startup, mocker, local_a5):
    od, _ = preview_startup
    od.diffusion_kv_cache_dtype = "mxfp8"
    mocker.patch("vllm_omni.platforms.npu.is_a5", return_value=local_a5)
    vote = mocker.patch("vllm_omni.diffusion.models.magi2.attention_parallel.agree_enabled", return_value=False)
    build = mocker.patch.object(model, "Magi2PreviewTransformer")
    with pytest.raises(NotImplementedError, match="MXFP8.*Ascend 950"):
        pipeline.Magi2Pipeline(od)
    vote.assert_called_once_with(Magi2ParallelGroup(None, 2, 1), local_a5)
    build.assert_not_called()


def test_preview_mixed_rejects_missing_peer_kernel(preview_startup, mocker):
    od, _ = preview_startup
    od.quantization_config = _mixed()
    probe = mocker.patch.object(sd, "check_local_moe_backend")
    vote = mocker.patch("vllm_omni.diffusion.models.magi2.attention_parallel.agree_enabled", return_value=False)
    build = mocker.patch.object(model, "Magi2PreviewTransformer")
    with pytest.raises(RuntimeError, match="another rank"):
        pipeline.Magi2Pipeline(od)
    probe.assert_called_once_with(True)
    vote.assert_called_once_with(Magi2ParallelGroup(None, 2, 1), True)
    build.assert_not_called()


def test_preview_quantized_startup_checks_dlo_and_backend(preview_startup, mocker):
    od, plan = preview_startup
    od.quantization_config = _mixed()
    build = mocker.patch.object(model, "Magi2PreviewTransformer")
    plan.uses_allgather.return_value = True
    with pytest.raises(ValueError, match="AllGather mmap DLO"):
        pipeline.Magi2Pipeline(od)
    plan.uses_allgather.return_value = False
    with pytest.raises(RuntimeError, match="local_moe_ffn_mixed_w4a4_w8a8"):
        pipeline.Magi2Pipeline(od)
    build.assert_not_called()


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
def test_mx_experts_allocate_only_final_banks(monkeypatch, method):
    config = Magi2MultiHeadMoEConfig(128, 2, 4, 2, 256, torch.bfloat16)
    monkeypatch.setattr(
        Magi2MultiHeadMoE, "_create_unquantized_weights", lambda self: pytest.fail("temporary BF16 banks")
    )
    moe = Magi2MultiHeadMoE(config, quant_config=build_quant_config(method), prefix="moe")
    divisor = 2 if method == "mxfp4" else 1
    assert moe.W_gate.shape == moe.W_up.shape == (8, 256, 64 // divisor)
    assert moe.W_down.shape == (8, 64, 256 // divisor)
    assert moe.W_gate_scale.shape == moe.W_up_scale.shape == (8, 256, 2)
    assert moe.W_down_scale.shape == (8, 64, 8)


def test_reject_partial_shared_skip():
    with pytest.raises(ValueError, match="one precision"):
        _tiny(_offline(ignored_layers=["transformer.block.layers.1.mlp.shared_expert_fc1"]))


@pytest.mark.parametrize(
    "component,layer",
    [
        ("transformer", "shared_expert_fc1"),
        ("transformer.shared_experts", "moe_mlp"),
        ("transformer.shared_experts", "split_linear"),
    ],
)
def test_reject_misplaced_mixed_skip(component, layer):
    config = _mixed()
    config.resolve(component).ignored_layers = [f"transformer.block.layers.1.mlp.{layer}"]
    with pytest.raises(ValueError, match="ignored_layers.*component"):
        _tiny(config)


@pytest.mark.parametrize("skip", ["none", "uniform", "mixed"])
def test_bf16_fused_only(mocker, monkeypatch, backend, skip):
    names = [
        "moe_mlp",
        "shared_expert_fc1",
        "shared_expert_fc2",
        "modality_specific_shared_expert_fc1",
        "modality_specific_shared_expert_fc2",
    ]
    paths = ["transformer.block.layers.1.mlp." + name for name in names]
    cfg = None
    if skip == "uniform":
        cfg = _offline(ignored_layers=paths)
    elif skip == "mixed":
        cfg = _mixed()
        cfg.resolve("transformer").ignored_layers = paths[:1]
        cfg.resolve("transformer.shared_experts").ignored_layers = paths[1:]
    layer = _tiny(cfg).layers[1].mlp
    assert all(getattr(layer, name).mx_method is None for name in names)
    if skip == "mixed":
        assert layer.split_linear.mx_method.spec == GroupedMXWeightSpec("mxfp4", scale_alg=2)
    x, dispatcher = _inputs()
    output = torch.randn_like(x)
    backend.local_moe_ffn_bf16.return_value = (x.view(5, 2, 64), output)
    routed, shared = layer.run_experts(x, x, dispatcher)
    kw = backend.local_moe_ffn_bf16.call_args.kwargs
    assert "fused" not in kw and kw["x_shared"] is x and kw["shared_group_sizes"] == [2, 0, 3]
    assert kw["w_gate"].shape == (8, 64, 256) and kw["w_gate"].dtype == torch.bfloat16
    assert kw["w_shared_fc1"].shape == (4, 256, 128)
    assert kw["w_shared_fc2"].shape == (4, 128, 128)
    assert "weight_dtype" not in kw and "gate_scale" not in kw
    assert shared is output
    monkeypatch.setattr(layer, "merge_linear", torch.nn.Identity())
    monkeypatch.setattr(layer, "_shared_experts", mocker.Mock(side_effect=AssertionError))
    torch.testing.assert_close(layer.combine(shared, routed, dispatcher), x + output)
    backend.local_moe_ffn_bf16.return_value = (x.view(5, 2, 64), None)
    with pytest.raises(RuntimeError, match="shared output"):
        layer.run_experts(x, x, dispatcher)


def test_sp_keeps_shared_tokens_local(mocker, backend):
    layer = _tiny(None).layers[1].mlp
    x, dispatcher = _inputs()
    moe = layer.moe_mlp
    remote = x.new_zeros((9, 2, 64))
    mocker.patch.object(moe, "_dispatch_heads", return_value=(remote, [5, 4]))
    restore = mocker.patch.object(moe, "_restore_heads", return_value=x)
    backend.local_moe_ffn_bf16.return_value = (remote, x)
    _, shared = layer.run_experts(x, x, dispatcher)
    args, kw = backend.local_moe_ffn_bf16.call_args
    assert args[0] is remote and kw["topk_probs"].shape == (2, 9, 2)
    assert shared is x and kw["x_shared"] is x and kw["shared_group_sizes"] == [2, 0, 3]
    restore.assert_called_once_with(remote, [5, 4])


@pytest.mark.parametrize("overlap", [False, True])
def test_ulysses_preserves_mxfp8_policy(mocker, monkeypatch, overlap):
    options = attention.Magi2NpuOptions(ulysses_overlap=overlap)
    kernel = attention.Magi2PackedAttentionKernel(-1.0, options, kv_quant_dtype="mxfp8")
    q = torch.randn(8, 4, 64, dtype=torch.bfloat16)
    group = Magi2ParallelGroup(None, 1, 0)
    monkeypatch.setattr(attention, "get_magi2_ulysses_group", lambda: group)
    monkeypatch.setattr(attention, "_overlap_layout", lambda *a, **kw: ("test",) if overlap else None)
    monkeypatch.setattr(attention, "_OVERLAP_VALIDATED", {("test",)})
    monkeypatch.setattr(attention, "_OVERLAP_BAD_LAYOUTS", set())
    plain = mocker.patch.object(attention, "_ulysses_packed_attention_plain", return_value=q)
    chunked = mocker.patch.object(attention, "_ulysses_packed_attention_overlap", return_value=q)
    metadata = AttentionMetadata(extra={"magi2_varlen": VarlenHandler(None, None), "magi2_split_sizes": [8]})
    assert kernel(q, q, q, metadata) is q
    assert plain.call_args.kwargs["mxfp8"] is True
    if overlap:
        assert chunked.call_args.kwargs["mxfp8"] is True
        assert chunked.call_args.kwargs["chunks"] == 2
        assert len(attention._OVERLAP_VALIDATED) == 2
        assert kernel(q, q, q, metadata) is q
        assert plain.call_count == 1
        assert chunked.call_count == 2
    else:
        chunked.assert_not_called()


def test_mxfp8_npu_boundary(mocker, monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.npu import attention_ops

    backend = mocker.Mock()
    monkeypatch.setattr(attention_ops, "mxfp8_attention_with_sink", backend)
    q, k, v = torch.randn(3, 8, 2, 64, dtype=torch.bfloat16).unbind()
    cu = torch.tensor([0, 3, 8], dtype=torch.int32)
    sink = torch.randn(1, 2)
    out = packed_attention_with_sink(q, k, v, VarlenHandler(cu, cu), sink=sink, mxfp8=True)
    assert out is backend.return_value
    backend.assert_called_once_with(q, k, v, cu, sink)
    with pytest.raises(NotImplementedError, match="softcap"):
        packed_attention_with_sink(q, k, v, VarlenHandler(cu, cu), softcap=1.0, mxfp8=True)


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
def test_ep_padding_and_empty_rank(method):
    cfg = Magi2MultiHeadMoEConfig(192, 3, 2, 1, 128, torch.bfloat16)
    layer = Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 2, 1), quant_config=_offline(method), prefix="moe")
    for param in (layer.W_gate, layer.W_gate_scale, layer.W_down, layer.W_down_scale):
        source = torch.arange(6, dtype=torch.uint8).view(6, 1, 1).expand(6, *param.shape[1:])
        local = layer.ep_slice(source.view(param.dtype)).view(torch.uint8)
        assert local.shape == param.shape
        assert local[:, 0, 0].tolist() == [4, 5, 0, 0]
    empty = Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 4, 3), quant_config=_offline(method), prefix="moe")
    assert not empty.has_real_moe_heads
    assert not empty.ep_slice(source).any()


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
def test_offline_ep_weight_and_scale_must_use_same_rows(monkeypatch, method):
    from vllm_omni.diffusion.models.magi2.layers.native import mh_moe

    group = Magi2ParallelGroup(None, 2, 1)
    monkeypatch.setattr(mh_moe, "get_magi2_ep_group", lambda: group)
    layer = _tiny(_offline(method))
    weights = {k: torch.zeros_like(v) for k, v in layer.state_dict().items()}
    name = "block.layers.1.mlp.moe_mlp.W_gate"
    assert weights[name].shape[0] == 4
    assert layer.load_weights(weights.items()) == set(weights)
    scale = weights[name + "_scale"]
    weights[name + "_scale"] = torch.cat((scale, scale + 1))
    with pytest.raises(ValueError, match="expert rows"):
        layer.load_weights(reversed(weights.items()))
    weights[name] = torch.cat((weights[name], weights[name]))
    assert layer.load_weights(reversed(weights.items())) == set(weights)
    assert torch.equal(layer.layers[1].mlp.moe_mlp.W_gate_scale, scale + 1)


@pytest.mark.parametrize("method,activation", [("mxfp4", "fp4"), ("mxfp8", "fp8")])
def test_grouped_linear_mx_precision(mocker, method, activation):
    from vllm_omni.diffusion.models.magi2.layers.npu import mx_linear

    layer = Magi2GroupedLinear(128, 128, quant_config=build_quant_config(method), prefix="proj")
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    op = mocker.patch.object(mx_linear, "grouped_linear", return_value=x)
    assert layer(x) is x
    op.assert_called_once()
    spec = op.call_args.kwargs["spec"]
    assert (spec.method, spec.act_quant) == (method, activation)


@pytest.mark.parametrize("method,act", [("mxfp4", "fp8"), ("mxfp8", "fp4")])
def test_magi2_layers_reject_unsupported_precision_pair(mocker, method, act):
    spec = mocker.Mock(spec=GroupedMXWeightSpec, method=method, act_quant=act)
    linear = Magi2GroupedLinear(128, 128)
    moe = Magi2MultiHeadMoE(Magi2MultiHeadMoEConfig(128, 2, 4, 2, 256, torch.bfloat16))
    with pytest.raises(NotImplementedError, match=f"{method}.*{act}"):
        linear.create_grouped_quant_method("proj", spec)
    with pytest.raises(NotImplementedError, match=f"{method}.*{act}"):
        moe.create_grouped_quant_method("moe", spec)


@pytest.mark.parametrize("mx", [False, True])
def test_sd_errors_propagate(backend, mx):
    op = backend.local_moe_ffn_mixed_w4a4_w8a8 if mx else backend.local_moe_ffn_bf16
    op.side_effect = RuntimeError("SD kernel failed")
    layer = _tiny(_mixed(True) if mx else None).layers[1].mlp
    x, dispatcher = _inputs()
    with pytest.raises(RuntimeError, match="SD kernel failed"):
        layer.run_experts(x, x, dispatcher)
    op.assert_called_once()


@pytest.mark.parametrize(
    "serialized,routed,shared",
    [
        (False, None, None),
        (False, "mxfp4", "mxfp8"),
        (False, "MXFP4", "MXFP8"),
        (True, "mxfp4", "mxfp8"),
        (True, "MXFP4", "MXFP8"),
    ],
)
def test_preview_mixed_checkpoint_policy(tmp_path, serialized, routed, shared):
    if routed is not None:
        disk = {
            "quant_method": routed,
            "is_checkpoint_mxfp4_serialized": serialized,
            "mxfp4_scale_alg": 2,
            "shared_experts": {"quant_method": shared, "is_checkpoint_mxfp8_serialized": serialized},
        }
        _write_config(tmp_path, disk)
    for cfg in [_mixed(), None] if routed is not None else [_mixed()]:
        config = pipeline._resolve_magi2_quant_config(OmniDiffusionConfig(quantization_config=cfg), tmp_path)
        transformer = _tiny(config)
        layer = transformer.layers[1].mlp
        assert layer.moe_mlp.mx_method.spec == GroupedMXWeightSpec("mxfp4", serialized, 2)
        assert layer.merge_linear.mx_method.spec == layer.moe_mlp.mx_method.spec
        for name in (
            "shared_expert_fc1",
            "shared_expert_fc2",
            "modality_specific_shared_expert_fc1",
            "modality_specific_shared_expert_fc2",
        ):
            bank = getattr(layer, name)
            assert bank.mx_method.spec == GroupedMXWeightSpec("mxfp8", serialized)
            assert bank.weight.dtype == torch.float8_e4m3fn
            assert bank.weight_scale.dtype == torch.uint8
        if serialized:
            weights = {k: torch.zeros_like(v) for k, v in transformer.state_dict().items()}
            key = "block.layers.1.mlp.shared_expert_fc1.weight"
            assert weights[key].shape == (256, 128)
            assert transformer.load_weights(reversed(weights.items())) == set(weights)
            weights[key] = weights[key].view(torch.uint8)[:, ::2]
            with pytest.raises(ValueError, match="requires torch.float8"):
                transformer.load_weights(weights.items())


@pytest.mark.parametrize(
    "scale,shared,error",
    [
        (0, {"method": "mxfp8"}, "scale_alg"),
        (2, {"method": "mxfp4"}, "shared_experts"),
        (2, {"method": "mxfp8", "is_checkpoint_mxfp8_serialized": True}, "serialization mode"),
        (2, None, "shared_experts"),
    ],
)
def test_invalid_mixed_spec(tmp_path, scale, shared, error):
    cfg = build_quant_config(
        {
            "transformer": {"method": "mxfp4", "mxfp4_scale_alg": scale},
            "transformer.shared_experts": shared,
        }
    )
    with pytest.raises(ValueError, match=error):
        pipeline._resolve_magi2_quant_config(OmniDiffusionConfig(quantization_config=cfg), tmp_path)
