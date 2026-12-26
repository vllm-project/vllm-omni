# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from vllm.distributed import parallel_state

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.common_layers import Magi2GroupedLinear, ModalityDispatcher
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _resolve_linear_quant_config
from vllm_omni.diffusion.models.magi2.projections import Magi2Projections, load_linear
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("method", ["mxfp8", "int8"])
@pytest.mark.parametrize("modalities", [1, 3])
@torch.no_grad()
def test_online_projection_cpu_staging(monkeypatch, method, modalities):
    from vllm_omni.platforms.npu import is_a5

    if not torch.npu.is_available() or not is_a5():
        pytest.skip("requires Ascend 950")
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    spec = {"method": "online", "linear": {"weight": "mxfp8"}} if method == "mxfp8" else {"method": "int8"}
    config = _resolve_linear_quant_config(SimpleNamespace(quantization_config={"transformer": spec}))
    name = "attention.linear_qkv"
    index = 0 if modalities == 3 else 2
    factory = Magi2Projections(config, torch.device("cpu"), f"transformer.block.layers.{index}")
    projection = factory.linear(name, 128, 384, num_experts=modalities, dtype=torch.bfloat16, bias=False)
    gen = torch.Generator().manual_seed(42)
    weight = torch.randn(modalities * 384, 128, dtype=torch.bfloat16, generator=gen)
    loaded = load_linear(projection, weight, name) if modalities == 1 else projection.load_projection(weight, name)
    assert loaded == {f"{name}.{key}" for key, _ in projection.named_parameters()}
    for layer in [projection] if modalities == 1 else projection.linears:
        assert layer.weight.device.type == "cpu"
        assert layer.weight.element_size() == 1
        assert layer.weight.dtype == (torch.int8 if method == "int8" else torch.float8_e4m3fn)
        assert layer.weight_scale.device == layer.weight.device
        assert layer.weight_scale.numel() > 0
        assert all(buffer.device.type == "cpu" for buffer in layer.buffers())

    reference = Magi2GroupedLinear(128, 384, num_experts=modalities, dtype=torch.bfloat16)
    reference.weight.copy_(weight)
    x = torch.randn(128, 128, dtype=torch.bfloat16, generator=gen).to("npu")
    dispatcher = ModalityDispatcher(torch.tensor([0] * 64 + [1] * 48 + [2] * 16), 3) if modalities == 3 else None
    expected = reference.to("npu")(x, dispatcher).cpu().float()
    projection.to("npu")
    output = projection(x, dispatcher) if modalities == 3 else projection(x)
    actual = output.cpu().float()
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    assert F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0).item() > 0.98
    assert (actual - expected).norm() / expected.norm() < 0.2


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("method", ["mxfp8", "int8"])
@torch.no_grad()
def test_pipeline_online_cpu_load(monkeypatch, tmp_path, method):
    from vllm.config.load import LoadConfig

    from tests.diffusion.models.magi2.test_native_preview import _initialize_tiny_model, _tiny_config
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.models.magi2 import pipeline_magi2
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
    from vllm_omni.platforms.npu import is_a5

    if not torch.npu.is_available() or not is_a5():
        pytest.skip("requires Ascend 950")
    monkeypatch.setattr(parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(pipeline_magi2, "get_magi2_replica_group", lambda _: SimpleNamespace(rank=1))
    monkeypatch.setattr(pipeline_magi2, "_REQUIRED_CHECKPOINT_PATHS", ())
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda *args, **kwargs: None)
    tiny = _tiny_config(torch.bfloat16)
    tiny = replace(tiny, hidden_size=128, head_dim=64, moe=replace(tiny.moe, layers=()))
    monkeypatch.setattr(pipeline_magi2, "MAGI2_PREVIEW_CONFIG", tiny)
    reference = Magi2PreviewTransformer(tiny)
    _initialize_tiny_model(reference, seed=42)
    spec = {"method": "online", "linear": {"weight": "mxfp8"}} if method == "mxfp8" else {"method": "int8"}
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="Magi2Pipeline",
        dtype=torch.bfloat16,
        quantization_config={"transformer": spec},
        enable_layerwise_offload=True,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), config)

    def weights(model):
        assert isinstance(model, pipeline_magi2.Magi2Pipeline)
        assert all(p.device.type == "cpu" for p in model.transformer.parameters() if not p.is_meta)
        yield from reference.state_dict(prefix="transformer.").items()

    monkeypatch.setattr(loader, "get_all_weights", weights)
    pipe = loader.load_model(load_device="cpu", device=torch.device("npu:0"))
    qkv = pipe.transformer.block.layers[0].attention.linear_qkv
    assert len(qkv.linears) == 3
    for layer in qkv.linears:
        assert layer.weight.dtype == (torch.int8 if method == "int8" else torch.float8_e4m3fn)
        assert layer.weight.device == layer.weight_scale.device == torch.device("cpu")
        assert layer.weight_scale.numel() > 0
